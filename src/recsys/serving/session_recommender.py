from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from recsys.config import AppConfig
from recsys.models.session_fusion import SessionFusion
from recsys.ranking.ranking_service import RankingService
from recsys.retrieval.retrieval_service import RetrievalService
from recsys.serving.diversity import apply_genre_diversity, filter_already_seen
from recsys.serving.explanations import build_reason_detail
from recsys.serving.preferences import era_match, mood_match_score
from recsys.serving.score_utils import to_display_scores


@dataclass
class SessionRecommendResult:
    item_ids: list[int]
    scores: list[float]
    reasons: list[str]
    reason_details: list[str]
    source: str


class SessionRecommender:
    """Session-aware retrieval: fuse session + history, or mood/era preference ranking."""

    def __init__(
        self,
        config: AppConfig,
        retrieval: RetrievalService,
        ranking: RankingService | None,
        items_df: pd.DataFrame,
        fusion: SessionFusion | None,
    ):
        self.config = config
        self.retrieval = retrieval
        self.ranking = ranking
        self.items = items_df.set_index("item_id", drop=False)
        self.fusion = fusion
        self._item_emb_cache: dict[int, np.ndarray] = {}

    @classmethod
    def from_services(
        cls,
        config: AppConfig,
        retrieval: RetrievalService,
        ranking: RankingService | None,
        items_df: pd.DataFrame,
        fusion_ckpt: dict | None,
    ) -> SessionRecommender:
        fusion = None
        if fusion_ckpt:
            dim = fusion_ckpt.get("embedding_dim", config.embedding_dim)
            fusion = SessionFusion(dim)
            fusion.load_state_dict(fusion_ckpt["model_state"])
            fusion.eval()
        return cls(config, retrieval, ranking, items_df, fusion)

    def _item_row(self, item_id: int) -> pd.Series | None:
        if item_id not in self.items.index:
            return None
        return self.items.loc[item_id]

    def _encode_session_items(self, session_item_ids: list[int]) -> np.ndarray | None:
        if not session_item_ids:
            return None
        embs = []
        for iid in session_item_ids[:3]:
            emb = self.retrieval.encode_items_sync([iid])
            if emb is not None:
                embs.append(emb[0])
        if not embs:
            return None
        return np.mean(embs, axis=0).astype(np.float32)

    def _fuse_query(self, user_emb: np.ndarray, session_emb: np.ndarray | None) -> np.ndarray:
        if session_emb is None or self.fusion is None:
            if session_emb is not None:
                combined = 0.65 * user_emb + 0.35 * session_emb
                norm = np.linalg.norm(combined)
                return (combined / norm if norm > 0 else combined).astype(np.float32)
            return user_emb
        with torch.no_grad():
            u = torch.tensor(user_emb.reshape(1, -1), dtype=torch.float32)
            s = torch.tensor(session_emb.reshape(1, -1), dtype=torch.float32)
            out = self.fusion(u, s).numpy()
        return out.astype(np.float32)

    def _preference_scores(
        self,
        item_ids: list[int],
        mood: str | None,
        era: str | None,
    ) -> dict[int, float]:
        scores: dict[int, float] = {}
        for iid in item_ids:
            row = self._item_row(iid)
            if row is None:
                scores[iid] = 0.0
                continue
            genres = str(row.get("genres", ""))
            year = row.get("year")
            year_int = int(year) if year is not None and not (isinstance(year, float) and np.isnan(year)) else None
            m = mood_match_score(genres, mood)
            e = 1.0 if era_match(year_int, era) else 0.0
            scores[iid] = 0.6 * m + 0.4 * e
        return scores

    def _assign_reason(
        self,
        item_id: int,
        session_ids: set[int],
        history_ids: set[int],
        mood: str | None,
        era: str | None,
        retrieval_score: float,
        pref_score: float,
    ) -> str:
        row = self._item_row(item_id)
        if item_id in session_ids:
            return "session context"
        if item_id in history_ids:
            return "history"
        if row is not None:
            genres = str(row.get("genres", ""))
            year = row.get("year")
            year_int = int(year) if year is not None and not (isinstance(year, float) and np.isnan(year)) else None
            if mood_match_score(genres, mood) > 0.2 or (era and era != "no_preference" and era_match(year_int, era)):
                return "preference matching"
        if pref_score >= 0.35:
            return "preference matching"
        if retrieval_score > 0.5:
            return "history"
        return "preference matching"

    def recommend(
        self,
        user_batch: dict[str, torch.Tensor],
        history_ids: list[int],
        session_item_ids: list[int],
        mood: str | None,
        era: str | None,
        top_k: int,
        fresh_start: bool,
    ) -> SessionRecommendResult:
        session_ids = set(session_item_ids[:3])
        history_set = set(history_ids)

        if fresh_start:
            return self._recommend_fresh_start(mood, era, top_k, session_ids, history_set)

        user_emb = self.retrieval.encode_user_sync(user_batch)
        session_emb = self._encode_session_items(session_item_ids)
        query = self._fuse_query(user_emb[0], session_emb)

        candidate_ids, retrieval_scores = self.retrieval.retrieve_with_embedding_sync(
            query, self.config.retrieval.top_k
        )
        candidate_ids, retrieval_scores = self._apply_era_filter(
            candidate_ids, retrieval_scores, era
        )

        ranked = list(zip(candidate_ids, retrieval_scores))
        if self.ranking and len(candidate_ids) > 0:
            uid = int(user_batch["user_ids"][0].item())
            ranked = self.ranking.rank_sync(uid, candidate_ids, retrieval_scores, top_k=None)

        pref = self._preference_scores([r[0] for r in ranked], mood, era)
        boosted = []
        for iid, score in ranked:
            boost = pref.get(iid, 0.0)
            boosted.append((iid, float(score) + 0.15 * boost))
        boosted.sort(key=lambda x: x[1], reverse=True)
        exclude = session_ids | history_set
        boosted = filter_already_seen(boosted, exclude)
        genre_map = {
            int(row["item_id"]): str(row.get("genres", ""))
            for _, row in self.items.iterrows()
        }
        boosted = apply_genre_diversity(boosted, genre_map, top_k)
        session_titles = [
            str(self._item_row(i)["title"]) if self._item_row(i) is not None else ""
            for i in session_item_ids[:3]
        ]

        reasons, details = [], []
        ret_map = dict(zip(candidate_ids, retrieval_scores))
        for iid, score in boosted:
            reason = self._assign_reason(
                iid, session_ids, history_set, mood, era,
                ret_map.get(iid, 0.0), pref.get(iid, 0.0),
            )
            row = self._item_row(iid)
            title = str(row["title"]) if row is not None else f"Movie #{iid}"
            genres = str(row.get("genres", "")) if row is not None else ""
            year = row.get("year") if row is not None else None
            year_int = int(year) if year is not None and not (isinstance(year, float) and np.isnan(year)) else None
            reasons.append(reason)
            details.append(
                build_reason_detail(reason, title, genres, year_int, mood, era, session_titles)
            )

        raw_scores = [r[1] for r in boosted]
        return SessionRecommendResult(
            item_ids=[r[0] for r in boosted],
            scores=to_display_scores(raw_scores),
            reasons=reasons,
            reason_details=details,
            source="session_ranked",
        )

    def _recommend_fresh_start(
        self,
        mood: str | None,
        era: str | None,
        top_k: int,
        session_ids: set[int],
        history_set: set[int],
    ) -> SessionRecommendResult:
        mood_centroid = self.retrieval.mood_centroid_embedding(mood)
        candidate_ids, retrieval_scores = self.retrieval.retrieve_with_embedding_sync(
            mood_centroid, self.config.retrieval.top_k
        )
        candidate_ids, retrieval_scores = self._apply_era_filter(
            candidate_ids, retrieval_scores, era
        )
        pref = self._preference_scores(candidate_ids, mood, era)

        combined = []
        for iid, rscore in zip(candidate_ids, retrieval_scores):
            pscore = pref.get(iid, 0.0)
            combined.append((iid, 0.45 * float(rscore) + 0.55 * pscore, pscore, float(rscore)))
        combined.sort(key=lambda x: x[1], reverse=True)
        combined = filter_already_seen(
            [(c[0], c[1]) for c in combined], session_ids | history_set
        )
        genre_map = {int(row["item_id"]): str(row.get("genres", "")) for _, row in self.items.iterrows()}
        combined = apply_genre_diversity(combined, genre_map, top_k)

        reasons, details = [], []
        for iid, score in combined:
            pscore = pref.get(iid, 0.0)
            reason = self._assign_reason(iid, session_ids, history_set, mood, era, 0.0, pscore)
            if reason == "history" and not history_set:
                reason = "preference matching"
            row = self._item_row(iid)
            title = str(row["title"]) if row is not None else f"Movie #{iid}"
            genres = str(row.get("genres", "")) if row is not None else ""
            year = row.get("year") if row is not None else None
            year_int = int(year) if year is not None and not (isinstance(year, float) and np.isnan(year)) else None
            reasons.append(reason)
            details.append(build_reason_detail(reason, title, genres, year_int, mood, era, []))

        raw_scores = [c[1] for c in combined]
        return SessionRecommendResult(
            item_ids=[c[0] for c in combined],
            scores=to_display_scores(raw_scores),
            reasons=reasons,
            reason_details=details,
            source="preference_retrieval",
        )

    def _apply_era_filter(
        self,
        item_ids: list[int],
        scores: list[float],
        era: str | None,
    ) -> tuple[list[int], list[float]]:
        if not era or era == "no_preference":
            return item_ids, scores
        filtered_ids: list[int] = []
        filtered_scores: list[float] = []
        for iid, sc in zip(item_ids, scores):
            row = self._item_row(iid)
            if row is None:
                continue
            year = row.get("year")
            year_int = int(year) if year is not None and not (isinstance(year, float) and np.isnan(year)) else None
            if era_match(year_int, era):
                filtered_ids.append(iid)
                filtered_scores.append(sc)
        if not filtered_ids:
            return item_ids[: self.config.retrieval.top_k], scores[: self.config.retrieval.top_k]
        return filtered_ids, filtered_scores
