# src/data/material_scope_resolver.py
"""共用教材範圍解析與隔離服務（Phase 1F-3 Step 0）

單一真相來源，供以下模組共用：
- QAService（AI 學習助教教材檢索）
- ConversationService（Workspace 對話教材隔離）
- 未來 AI 個人化練習（出題與自動批改教材依據範圍）

嚴格隔離規則：
1. 全域模式（allowed_material_ids is None）：
   - 必須指定非空 subject，嚴格透過 MappingService.is_subject_compatible() 進行科目隔離。
   - 未指定 subject 一律回傳空清單，不跨科撈取教材。
2. Workspace 白名單模式（allowed_material_ids is not None）：
   - 空清單 [] 嚴格回傳空結果，絕不回退檢索全域教材或同科目教材。
   - 非空清單僅允許 m["material_id"] 屬於白名單之教材（允許同一資料夾混用跨科目教材）。
   - 若呼叫端同時指定單一 material_id 或子集合 material_ids，強制與白名單取交集；
     越權 ID 一律剔除，絕不跨資料夾檢索。
3. 懸空 ID 防禦：白名單中若包含已於 MaterialService 刪除的 material_id，安全忽略且不放寬範圍。
"""

from typing import Any, Dict, Iterable, List, Optional, Set

from src.data.mapping_service import MappingService


class MaterialScopeResolver:
    """全域科目隔離與 Workspace 白名單教材範圍解析器"""

    @staticmethod
    def normalize_allowed_material_ids(
        allowed_material_ids: Optional[Iterable[str]],
    ) -> Optional[List[str]]:
        """正規化白名單教材 ID 清單：
        - None -> None（代表全域模式）
        - 空清單／無效空字串元素 -> []（代表嚴格無可用教材之 Workspace 模式）
        - 禁止傳入單一字串避免逐字拆解成字元清單
        """
        if allowed_material_ids is None:
            return None
        if isinstance(allowed_material_ids, (str, bytes)):
            raise ValueError("allowed_material_ids 必須為教材 ID 集合（list/tuple/set），不可為單一字串")

        normalized: List[str] = []
        seen: Set[str] = set()
        for item in allowed_material_ids:
            if not isinstance(item, str):
                continue
            mid = item.strip()
            if not mid or mid in seen:
                continue
            seen.add(mid)
            normalized.append(mid)
        return normalized

    @classmethod
    def resolve_scope(
        cls,
        all_materials: Optional[List[Dict[str, Any]]],
        *,
        subject: str = "",
        subject_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        material_id: Optional[str] = None,
        material_ids: Optional[Iterable[str]] = None,
        allowed_material_ids: Optional[Iterable[str]] = None,
        taxonomy_service: Optional[Any] = None,
        taxonomy_resolver: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """解析本次允許檢索之教材集合與隔離中繼資訊"""
        from src.data.taxonomy_models import is_placeholder_label

        pool = [m for m in (all_materials or []) if isinstance(m, dict)]
        clean_single_id = str(material_id or "").strip() or None
        clean_subject_id = str(subject_id or "").strip() or None
        requested_subset = cls.normalize_allowed_material_ids(material_ids)
        normalized_allowlist = cls.normalize_allowed_material_ids(allowed_material_ids)

        # 模式 A：Workspace 白名單模式（嚴格隔離，絕不回退全域）
        if normalized_allowlist is not None:
            if not normalized_allowlist:
                return {
                    "scope_mode": "workspace_allowlist",
                    "materials": [],
                    "allowed_material_ids": [],
                    "effective_material_ids": [],
                    "is_empty_allowlist": True,
                }

            allowed_set = set(normalized_allowlist)
            # 若呼叫端進一步縮小範圍（單一 material_id 或 material_ids 子集合），強制取交集
            effective_set = set(allowed_set)
            if requested_subset is not None:
                effective_set &= set(requested_subset)
            if clean_single_id is not None:
                effective_set &= {clean_single_id}

            if not effective_set:
                return {
                    "scope_mode": "workspace_allowlist",
                    "materials": [],
                    "allowed_material_ids": normalized_allowlist,
                    "effective_material_ids": [],
                    "is_empty_allowlist": False,
                }

            matched = [
                m for m in pool
                if str(m.get("material_id") or "").strip() in effective_set
            ]
            return {
                "scope_mode": "workspace_allowlist",
                "materials": matched,
                "allowed_material_ids": normalized_allowlist,
                "effective_material_ids": [
                    str(m.get("material_id") or "").strip() for m in matched
                ],
                "is_empty_allowlist": False,
            }

        # 模式 B：全域科目隔離模式（優先透過 TaxonomyResolver 支援正式 ID、別名與無子字串誤配）
        clean_subject = str(subject or "").strip()
        if not clean_subject and not clean_subject_id:
            # 容許使用者顯式指定單一「未分類教材」進行檢索與提問，但絕不洩漏其他已分類科目教材
            if clean_single_id is not None:
                explicit_unclassified = []
                for m in pool:
                    if str(m.get("material_id") or "").strip() != clean_single_id:
                        continue
                    m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
                    m_subj = str(m_tax.get("subject_name") or m.get("subject") or "").strip()
                    m_sid = m_tax.get("subject_id")
                    if not m_sid and is_placeholder_label(m_subj):
                        explicit_unclassified.append(m)
                if explicit_unclassified:
                    return {
                        "scope_mode": "explicit_unclassified_material",
                        "materials": explicit_unclassified,
                        "allowed_material_ids": None,
                        "effective_material_ids": [clean_single_id],
                        "is_empty_allowlist": False,
                    }
            return {
                "scope_mode": "global_subject",
                "materials": [],
                "allowed_material_ids": None,
                "effective_material_ids": [],
                "is_empty_allowlist": False,
            }

        matched = []
        for m in pool:
            m_tax = m.get("taxonomy") if isinstance(m.get("taxonomy"), dict) else {}
            m_sid = m_tax.get("subject_id")
            m_subj = str(m_tax.get("subject_name") or m.get("subject") or "").strip()
            if MappingService.is_subject_compatible(
                clean_subject,
                m_subj,
                exam_subject_id=clean_subject_id,
                material_subject_id=m_sid,
                workspace_id=workspace_id,
                taxonomy_service=taxonomy_service,
                taxonomy_resolver=taxonomy_resolver,
            ):
                matched.append(m)

        if requested_subset is not None:
            req_set = set(requested_subset)
            matched = [
                m for m in matched
                if str(m.get("material_id") or "").strip() in req_set
            ]

        if clean_single_id is not None:
            matched = [
                m for m in matched
                if str(m.get("material_id") or "").strip() == clean_single_id
            ]

        return {
            "scope_mode": "global_subject",
            "materials": matched,
            "allowed_material_ids": None,
            "effective_material_ids": [
                str(m.get("material_id") or "").strip() for m in matched
            ],
            "is_empty_allowlist": False,
        }

    @classmethod
    def filter_materials(
        cls,
        all_materials: Optional[List[Dict[str, Any]]],
        *,
        subject: str = "",
        subject_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        material_id: Optional[str] = None,
        material_ids: Optional[Iterable[str]] = None,
        allowed_material_ids: Optional[Iterable[str]] = None,
        taxonomy_service: Optional[Any] = None,
        taxonomy_resolver: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """便利方法：直接回傳符合隔離範圍的教材清單"""
        return cls.resolve_scope(
            all_materials,
            subject=subject,
            subject_id=subject_id,
            workspace_id=workspace_id,
            material_id=material_id,
            material_ids=material_ids,
            allowed_material_ids=allowed_material_ids,
            taxonomy_service=taxonomy_service,
            taxonomy_resolver=taxonomy_resolver,
        )["materials"]
