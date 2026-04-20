"""Conversation Memory Module"""

from collections import deque
from time import time
import re


class ConversationMemory:
    def __init__(self, max_length):
        self.memory = deque(maxlen=max_length)

    def summarize(self, answer):
        """Short summary for memory storage"""
        return " ".join(answer.split()[:50])

    def extract_entity(self, query):
        """
        Extract likely person/entity names.
        Captures 2+ consecutive capitalized words.
        Example:
        Peyton Lightner
        Chris Smith
        Tanner Gallagher
        """
        matches = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', query)
        return matches[0] if matches else None

    def add_to_memory(self, query, answer):
        summary = self.summarize(answer)
        entity = self.extract_entity(query)

        self.memory.append({
            "query": query,
            "summary": summary,
            "entity": entity,
            "timestamp": time()
        })

    def get_context(self):
        if not self.memory:
            return ""

        context = "Conversation History:\n"

        for item in self.memory:
            context += f"Q: {item['query']}\n"
            context += f"A: {item['summary']}\n\n"

        return context.strip()

    def get_last_entity(self):
        """
        Return most recent valid entity from memory
        """
        for item in reversed(self.memory):
            if item["entity"]:
                return item["entity"]
        return None