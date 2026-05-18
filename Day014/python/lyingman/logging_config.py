"""统一日志配置"""
import logging
import os
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from datetime import datetime
from typing import Optional
import sys


class ColoredFormatter(logging.Formatter):
    """彩色格式化器"""

    COLORS = {
        'DEBUG': '\033[36m',     # 青色
        'INFO': '\033[32m',      # 绿色
        'WARNING': '\033[33m',   # 黄色
        'ERROR': '\033[31m',     # 红色
        'CRITICAL': '\033[35m',  # 紫色
        'RESET': '\033[0m',
    }

    def format(self, record):
        if sys.stderr.isatty():
            levelname = record.levelname
            if levelname in self.COLORS:
                record.levelname = f"{self.COLORS[levelname]}{levelname}{self.COLORS['RESET']}"
        return super().format(record)


class StructuredFormatter(logging.Formatter):
    """结构化日志格式化器"""

    def format(self, record):
        record.timestamp = datetime.now().isoformat()
        return super().format(record)


def setup_logging(
    level: str = "INFO",
    log_dir: str = "logs",
    log_to_file: bool = True,
    log_to_console: bool = True,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
    structured: bool = False,
) -> dict:
    """
    配置日志系统

    Args:
        level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: 日志目录
        log_to_file: 是否输出到文件
        log_to_console: 是否输出到控制台
        max_bytes: 单个日志文件最大字节数
        backup_count: 保留的备份文件数量
        structured: 是否使用结构化日志

    Returns:
        logger配置字典
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    # 创建日志目录
    if log_to_file and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # 根日志配置
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # 清除现有处理器
    root_logger.handlers.clear()

    # 日志格式
    if structured:
        fmt = "%(timestamp)s | %(levelname)-8s | %(name)s | %(message)s"
        datefmt = "%Y-%m-%d %H:%M:%S"
    else:
        fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        datefmt = "%H:%M:%S"

    # 控制台处理器
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)

        if sys.stdout.isatty():
            formatter = ColoredFormatter(fmt, datefmt=datefmt)
        else:
            formatter = logging.Formatter(fmt, datefmt=datefmt)

        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    # 文件处理器 - 普通日志
    if log_to_file:
        file_handler = RotatingFileHandler(
            os.path.join(log_dir, "game.log"),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)

        # 游戏事件日志
        event_handler = TimedRotatingFileHandler(
            os.path.join(log_dir, "game_events.log"),
            when="midnight",
            interval=1,
            backupCount=30,
            encoding="utf-8",
        )
        event_handler.setLevel(logging.INFO)
        event_formatter = logging.Formatter(
            "%(asctime)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        event_handler.setFormatter(event_formatter)
        root_logger.addHandler(event_handler)

        # LLM调用日志
        llm_handler = RotatingFileHandler(
            os.path.join(log_dir, "llm_calls.log"),
            maxBytes=max_bytes // 2,
            backupCount=3,
            encoding="utf-8",
        )
        llm_handler.setLevel(logging.DEBUG)
        llm_formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%H:%M:%S"
        )
        llm_handler.setFormatter(llm_formatter)
        root_logger.addHandler(llm_handler)

    return {
        "level": level,
        "log_dir": log_dir,
        "log_to_file": log_to_file,
        "log_to_console": log_to_console,
    }


def get_logger(name: str) -> logging.Logger:
    """获取指定名称的logger"""
    return logging.getLogger(name)


def set_level(level: str):
    """设置日志级别"""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.getLogger().setLevel(log_level)
