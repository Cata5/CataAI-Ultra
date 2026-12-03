"""
src/notifications package for General Causal LM 48.5M Studio.
"""

from .webhook import WebhookNotifier, get_notifier

__all__ = ["WebhookNotifier", "get_notifier"]
