#!/usr/bin/env python3
"""
Quick test script for the recommender system.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from recommender import get_recommender
from book_mapper import create_mapper

def test_recommender():
    """Test the recommender with sample books."""
    print("=" * 60)
    print("TESTING BOOKMATCH RECOMMENDER")
    print("=" * 60)

    # Load recommender
    print("\n1. Loading recommender...")
    data_path = Path(__file__).parent.parent / "data_goodbooks_10k"
    recommender = get_recommender(data_path)
    print(f"✓ Loaded {len(recommender.books_df)} books")

    # Test search
    print("\n2. Testing book search...")
    results = recommender.search_books("dune", limit=5)
    print(f"✓ Found {len(results)} results for 'dune':")
    for book in results[:3]:
        print(f"   - {book['title']} by {book['authors']} (ID: {book['book_id']})")

    # Test mapper
    print("\n3. Testing book mapper...")
    mapper = create_mapper(recommender.books_df)
    book_id = mapper.find_match("Dune", "Frank Herbert")
    if book_id:
        print(f"✓ Matched 'Dune' to book_id: {book_id}")
        book_info = recommender.get_book_info(book_id)
        print(f"   Title: {book_info['title']}")
        print(f"   Author: {book_info['authors']}")
    else:
        print("✗ Could not match 'Dune'")

    # Test recommendations
    print("\n4. Testing cold-start recommendations...")
    test_books = ["The Martian", "Project Hail Mary", "Dune"]
    book_ids = []

    for title in test_books:
        results = recommender.search_books(title, limit=1)
        if results:
            book_ids.append(results[0]['book_id'])
            print(f"✓ Found: {title}")

    if book_ids:
        print(f"\n5. Generating recommendations based on {len(book_ids)} books...")
        recommendations = recommender.recommend_cold_start(book_ids, n_recommendations=10)

        print(f"✓ Got {len(recommendations)} recommendations:")
        print("\nTop 5 recommendations:")
        for idx, book in enumerate(recommendations[:5], 1):
            print(f"{idx}. {book['title']}")
            print(f"   by {book['authors']}")
            print(f"   ⭐ {book['average_rating']:.1f}/5")
            print(f"   💡 {book['explanation']}")
            print()

    print("=" * 60)
    print("TEST COMPLETE ✓")
    print("=" * 60)


if __name__ == "__main__":
    test_recommender()
