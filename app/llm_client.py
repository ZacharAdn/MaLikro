"""
Groq LLM Client for extracting book preferences from natural language input.
"""

import os
import json
import requests
from typing import Dict, List
from dotenv import load_dotenv


class GroqClient:
    """Client for Groq API to extract book preferences from natural language."""

    def __init__(self, api_key: str = None):
        """
        Initialize Groq client.

        Args:
            api_key: Groq API key. If None, reads from GROQ_API_KEY env variable.
        """
        if api_key is None:
            load_dotenv()
            api_key = os.getenv('GROQ_API_KEY')

        if not api_key:
            raise ValueError(
                "Groq API key not found. Please set GROQ_API_KEY environment variable "
                "or pass api_key parameter. Get your key at https://console.groq.com"
            )

        self.api_key = api_key
        self.api_url = "https://api.groq.com/openai/v1/chat/completions"
        self.model = "llama-3.3-70b-versatile"  # Upgraded for better multilingual support

    def extract_preferences(self, user_input: str) -> Dict[str, List[str]]:
        """
        Extract book preferences from natural language input.

        Args:
            user_input: Natural language description of book preferences

        Returns:
            Dictionary with extracted preferences:
            {
                'book_titles': ['Book 1', 'Book 2'],
                'author_names': ['Author 1', 'Author 2']
            }

        Examples:
            >>> client = GroqClient()
            >>> result = client.extract_preferences("I love Dune and The Martian")
            >>> result
            {'book_titles': ['Dune', 'The Martian'], 'author_names': []}
        """
        system_prompt = """You are a book preference extraction assistant. Extract book titles and author names from user input in ANY language (English, Hebrew, etc.).

CRITICAL: If book titles are in Hebrew, translate them to English. The database contains English titles only.

Return ONLY valid JSON in this exact format:
{
    "book_titles": ["exact book title in ENGLISH", "book title 2 in ENGLISH"],
    "author_names": ["author name 1", "author name 2"]
}

Examples:

Input: "I love Dune and The Martian"
Output: {"book_titles": ["Dune", "The Martian"], "author_names": []}

Input: "הזקן והים של המינגווי"
Output: {"book_titles": ["The Old Man and the Sea"], "author_names": ["Ernest Hemingway"]}

Input: "ספרים כמו אנה קרנינה או מלחמה ושלום"
Output: {"book_titles": ["Anna Karenina", "War and Peace"], "author_names": []}

Input: "ספרי קלאסיקה כמו הזקן והים"
Output: {"book_titles": ["The Old Man and the Sea"], "author_names": []}

Input: "Stephen King horror novels"
Output: {"book_titles": [], "author_names": ["Stephen King"]}

Input: "ספרי פנטזיה כמו הארי פוטר"
Output: {"book_titles": ["Harry Potter"], "author_names": []}

Input: "Books like Harry Potter and Hunger Games"
Output: {"book_titles": ["Harry Potter", "The Hunger Games"], "author_names": []}

Input: "ספרי מדע בדיוני כמו דיון"
Output: {"book_titles": ["Dune"], "author_names": []}

Input: "Isaac Asimov Foundation series"
Output: {"book_titles": ["Foundation"], "author_names": ["Isaac Asimov"]}

Rules:
- Extract exact book titles mentioned
- TRANSLATE Hebrew book titles to their English equivalents
- Extract author names when specified (translate if needed)
- If only genre/theme mentioned (no specific titles/authors), return empty lists
- Return proper JSON only, no explanations
- Always return English book titles, even if input is in Hebrew"""

        try:
            response = requests.post(
                self.api_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_input}
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.3,
                    "max_tokens": 200
                },
                timeout=10
            )

            response.raise_for_status()

            # Parse response
            data = response.json()
            content = data['choices'][0]['message']['content']
            preferences = json.loads(content)

            # Validate structure
            if 'book_titles' not in preferences:
                preferences['book_titles'] = []
            if 'author_names' not in preferences:
                preferences['author_names'] = []

            return preferences

        except requests.exceptions.RequestException as e:
            # API connection error
            print(f"Groq API error: {e}")
            return {'book_titles': [], 'author_names': []}

        except (json.JSONDecodeError, KeyError) as e:
            # JSON parsing error
            print(f"Response parsing error: {e}")
            return {'book_titles': [], 'author_names': []}

        except Exception as e:
            # Unexpected error
            print(f"Unexpected error in extract_preferences: {e}")
            return {'book_titles': [], 'author_names': []}


if __name__ == "__main__":
    # Simple test
    client = GroqClient()

    test_inputs = [
        "Books like Dune and The Martian",
        "Stephen King horror novels",
        "I love fantasy books"
    ]

    for test_input in test_inputs:
        print(f"\nInput: {test_input}")
        result = client.extract_preferences(test_input)
        print(f"Result: {result}")
