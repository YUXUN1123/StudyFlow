# src/data/service.py
"""
資料存取服務抽象層 (Data Service Layer)。
目前透過此模組統一讀取模擬資料，日後要升級為 SQLite、JSON 檔案或雲端 Supabase 時，
只需要在此模組內抽換存取邏輯，UI 介面層（pages）完全不需改動。
"""
from typing import List, Dict, Any
from .mock_data import (
    MOCK_TODAY_TASKS,
    MOCK_UPCOMING_EXAMS,
    MOCK_COURSES,
    MOCK_EXAM_ANALYSIS,
    MOCK_LEARNING_PROGRESS,
    MOCK_RECENT_MISTAKES,
)

class DataService:
    """提供統一的學習資料獲取介面"""

    @staticmethod
    def get_today_tasks() -> List[Dict[str, Any]]:
        """獲取今日讀書任務"""
        return MOCK_TODAY_TASKS

    @staticmethod
    def get_upcoming_exams() -> List[Dict[str, Any]]:
        """獲取近期考試資訊"""
        return MOCK_UPCOMING_EXAMS

    @staticmethod
    def get_my_courses() -> List[Dict[str, Any]]:
        """獲取我的課程列表"""
        return MOCK_COURSES

    @staticmethod
    def get_featured_exam_analysis() -> Dict[str, Any]:
        """獲取首頁焦點：最新教師考題分析結果"""
        return MOCK_EXAM_ANALYSIS

    @staticmethod
    def get_learning_progress() -> Dict[str, Any]:
        """獲取個人學習總進度"""
        return MOCK_LEARNING_PROGRESS

    @staticmethod
    def get_recent_mistakes() -> List[Dict[str, Any]]:
        """獲取最近錯題列表"""
        return MOCK_RECENT_MISTAKES
