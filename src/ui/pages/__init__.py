# src/ui/pages/__init__.py
"""頁面視圖模組"""
from .home import render_home_page
from .placeholder import render_placeholder_page
from .exams import render_exams_page

__all__ = ["render_home_page", "render_placeholder_page", "render_exams_page"]
