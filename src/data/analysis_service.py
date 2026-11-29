# src/data/analysis_service.py
"""
教師考題分析服務層 (Exam Analysis Service) - 第一階段：基礎統計引擎。
負責：
1. 依照「科目＋授課教師」進行主分析群組歸類，不同教師考卷嚴格分開統計
2. 支援「學年度」與「考試類型」交叉篩選
3. 統計指標：
   - 考卷總數
   - 題目總數
   - 各題型數量與比例 (%)
   - 各題型總配分與配分比例 (%)（僅在可確切解析配分時計算，不可將無配分當作 0 分，不足時標示「資料不足」）
   - 各頁面題目分布
   - 各份考卷基本統計明細
4. 原始題目追溯反查（保留考卷名稱、學年度、題號、題型、所在頁碼、題目內容與子題/表格/公式連結）
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from src.data.exam_service import ExamService
from src.data.question_service import QuestionService

class AnalysisService:
    """提供教師考題基礎統計與反查分析服務"""

    @classmethod
    def get_subject_teacher_groups(cls) -> List[Dict[str, str]]:
        """
        獲取所有可供分析的「科目＋授課教師」分組清單。
        若教師未填寫則顯示「未設定」，不自行猜測。
        """
        exams = ExamService.get_all_exams()
        groups_set = set()
        groups_list = []

        for e in exams:
            subject = e.get("subject", "").strip() or "未設定科目"
            teacher = e.get("teacher", "").strip()
            if not teacher or teacher == "未指定":
                teacher_display = "未設定教師"
            else:
                teacher_display = teacher

            group_key = (subject, teacher_display)
            if group_key not in groups_set:
                groups_set.add(group_key)
                groups_list.append({
                    "subject": subject,
                    "teacher": teacher_display,
                    "label": f"{subject} - {teacher_display}"
                })

        return sorted(groups_list, key=lambda x: x["label"])

    @classmethod
    def get_filter_options(cls, subject: str, teacher: str) -> Dict[str, List[str]]:
        """
        根據選定的「科目＋授課教師」，取得對應的學年度與考試類型清單供 UI 篩選。
        """
        exams = ExamService.get_all_exams()
        years = set()
        exam_types = set()

        for e in exams:
            e_sub = e.get("subject", "").strip() or "未設定科目"
            e_tea = e.get("teacher", "").strip()
            e_tea_display = "未設定教師" if (not e_tea or e_tea == "未指定") else e_tea

            if e_sub == subject and e_tea_display == teacher:
                y = e.get("year", "").strip()
                years.add(y if y else "未註明學年度")
                t = e.get("exam_type", "").strip()
                exam_types.add(t if t else "未指定類型")

        return {
            "years": ["全部學年度"] + sorted(list(years)),
            "exam_types": ["全部考試類型"] + sorted(list(exam_types))
        }

    @classmethod
    def _parse_score_value(cls, score_str: str, section_str: str) -> Optional[float]:
        """
        精準解析單題配分數值：
        1. 優先從題目自帶的 score (如 "(8%)", "(6分)") 解析
        2. 若無獨立 score 但大題 section 標明每題固定配分 (如 "每題2 分") 則嘗試套用
        3. 若無法確切辨識，回傳 None（絕不當作 0 分）
        """
        if score_str:
            m = re.search(r'\(?(\d+(?:\.\d+)?)\s*[%分]\)?', score_str)
            if m:
                try:
                    return float(m.group(1))
                except Exception:
                    pass

        # 檢查大題中是否有「每題 X 分」
        if section_str:
            m_sec = re.search(r'每題\s*(\d+(?:\.\d+)?)\s*分', section_str)
            if m_sec:
                try:
                    return float(m_sec.group(1))
                except Exception:
                    pass

        return None

    @classmethod
    def analyze_exams(
        cls,
        subject: str,
        teacher: str,
        selected_year: str = "全部學年度",
        selected_type: str = "全部考試類型"
    ) -> Dict[str, Any]:
        """
        核心統計計算：
        1. 依科目與教師篩選考卷
        2. 依學年度、考試類型次級篩選
        3. 計算 7 大統計維度並保留題目明細
        """
        all_exams = ExamService.get_all_exams()
        all_questions_map = QuestionService._load_all()

        # 1. 篩選符合條件的考卷
        matched_exams = []
        for e in all_exams:
            e_sub = e.get("subject", "").strip() or "未設定科目"
            e_tea = e.get("teacher", "").strip()
            e_tea_display = "未設定教師" if (not e_tea or e_tea == "未指定") else e_tea

            if e_sub != subject or e_tea_display != teacher:
                continue

            e_year = e.get("year", "").strip() or "未註明學年度"
            if selected_year != "全部學年度" and e_year != selected_year:
                continue

            e_type = e.get("exam_type", "").strip() or "未指定類型"
            if selected_type != "全部考試類型" and e_type != selected_type:
                continue

            matched_exams.append(e)

        if not matched_exams:
            return {
                "success": False,
                "message": "查無符合篩選條件的考卷資料！",
                "stats": {},
                "questions_detail": []
            }

        # 2. 彙整符合考卷的所有題目，並串接考卷中繼資料
        detailed_questions = []
        exam_summaries = []

        total_questions = 0
        type_counts: Dict[str, int] = {}
        type_scores: Dict[str, float] = {}
        type_score_counts: Dict[str, int] = {}  # 有配分紀錄的題數
        page_distribution: Dict[int, int] = {}
        total_identifiable_score = 0.0
        questions_with_score_count = 0

        for exam in matched_exams:
            exam_id = exam["id"]
            exam_filename = exam.get("filename", "")
            exam_year = exam.get("year", "未註明學年度")
            exam_type = exam.get("exam_type", "未指定類型")

            qs = all_questions_map.get(exam_id, [])
            exam_q_count = len(qs)
            total_questions += exam_q_count

            exam_type_counts: Dict[str, int] = {}
            for q in qs:
                q_type = q.get("question_type", "其他／待確認")
                page = q.get("page", 1)
                score_str = q.get("score", "")
                section_str = q.get("section", "")

                # 統計題型數量
                type_counts[q_type] = type_counts.get(q_type, 0) + 1
                exam_type_counts[q_type] = exam_type_counts.get(q_type, 0) + 1

                # 統計頁面分布
                page_distribution[page] = page_distribution.get(page, 0) + 1

                # 解析配分
                score_val = cls._parse_score_value(score_str, section_str)
                if score_val is not None:
                    type_scores[q_type] = type_scores.get(q_type, 0.0) + score_val
                    type_score_counts[q_type] = type_score_counts.get(q_type, 0) + 1
                    total_identifiable_score += score_val
                    questions_with_score_count += 1

                # 題目明細（保留追溯原始考卷的能力）
                detailed_questions.append({
                    "exam_id": exam_id,
                    "exam_filename": exam_filename,
                    "year": exam_year,
                    "exam_type": exam_type,
                    "q_id": q.get("id"),
                    "index": q.get("index"),
                    "display_number": q.get("display_number", f"第 {q.get('number')} 題"),
                    "number": q.get("number"),
                    "question_type": q_type,
                    "page": page,
                    "score_val": score_val,
                    "score_display": f"{score_val:.0f}分" if (score_val is not None and score_val.is_integer()) else (f"{score_val}分" if score_val is not None else "未標記配分"),
                    "stem": q.get("stem", ""),
                    "options": q.get("options", []),
                    "sub_questions": q.get("sub_questions", []),
                    "tables": q.get("tables", []),
                    "formulas": q.get("formulas", []),
                    "split_confidence": q.get("split_confidence", "高信心"),
                    "content_status": q.get("content_status", "內容完整")
                })

            exam_summaries.append({
                "exam_id": exam_id,
                "filename": exam_filename,
                "year": exam_year,
                "exam_type": exam_type,
                "question_count": exam_q_count,
                "type_breakdown": exam_type_counts
            })

        # 3. 計算比例與統計彙整
        type_percentages: Dict[str, float] = {}
        for t, count in type_counts.items():
            pct = round((count / total_questions) * 100, 1) if total_questions > 0 else 0.0
            type_percentages[t] = pct

        # 配分統計與完整性判定
        score_analysis = {
            "total_identifiable_score": round(total_identifiable_score, 1),
            "questions_with_score_count": questions_with_score_count,
            "total_questions": total_questions,
            "is_score_complete": (questions_with_score_count == total_questions and total_questions > 0),
            "type_scores": type_scores,
            "type_score_percentages": {}
        }

        if total_identifiable_score > 0:
            for t, sc in type_scores.items():
                sc_pct = round((sc / total_identifiable_score) * 100, 1)
                score_analysis["type_score_percentages"][t] = sc_pct

        stats = {
            "exam_count": len(matched_exams),
            "total_questions": total_questions,
            "type_counts": type_counts,
            "type_percentages": type_percentages,
            "score_analysis": score_analysis,
            "page_distribution": dict(sorted(page_distribution.items())),
            "exam_summaries": exam_summaries
        }

        return {
            "success": True,
            "message": f"成功完成統計！共納入 {len(matched_exams)} 份考卷、{total_questions} 道題目。",
            "stats": stats,
            "questions_detail": detailed_questions
        }
