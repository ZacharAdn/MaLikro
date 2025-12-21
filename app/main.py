#!/usr/bin/env python3
"""
BookMatch - Streamlit App
Discover books you'll love. Find them anywhere.
"""

import streamlit as st
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

from recommender import get_recommender
from book_api import get_api_client
from book_mapper import create_mapper

# Simple Hebrew to English book translation dictionary
HEBREW_TRANSLATIONS = {
    'הארי פוטר': 'harry potter',
    'שר הטבעות': 'lord of the rings',
    'ההוביט': 'the hobbit',
    'דיונה': 'dune',
    'המרסיאני': 'the martian',
    'משחקי הרעב': 'hunger games',
    'שיר של אש וקרח': 'game of thrones',
    'נסיך הרוח': 'name of the wind',
    '1984': '1984',
    'גאווה ודעה קדומה': 'pride and prejudice',
    'ענק נדיר': 'atlas shrugged',
}

# Page config
st.set_page_config(
    page_title="BookMatch - Discover Books You'll Love",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 0.5rem;
        color: #1f1f1f;
    }
    .tagline {
        font-size: 1.3rem;
        text-align: center;
        color: #555;
        margin-bottom: 2rem;
    }
    .book-card {
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
        background: white;
    }
    .book-title {
        font-weight: bold;
        font-size: 1.1rem;
        color: #1f1f1f;
    }
    .book-author {
        color: #555;
        font-size: 0.9rem;
    }
    .recommendation-explanation {
        font-style: italic;
        color: #666;
        font-size: 0.85rem;
        margin-top: 0.5rem;
        background: #f5f5f5;
        padding: 0.5rem;
        border-radius: 4px;
    }
    .selected-book-chip {
        display: inline-block;
        background: #1f77b4;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        margin: 0.2rem;
        font-size: 0.9rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
def init_session_state():
    if 'selected_books' not in st.session_state:
        st.session_state.selected_books = []
    if 'recommendations' not in st.session_state:
        st.session_state.recommendations = None
    if 'page' not in st.session_state:
        st.session_state.page = 'input'
    if 'search_results' not in st.session_state:
        st.session_state.search_results = []


@st.cache_resource
def load_recommender():
    """Load recommender (cached)."""
    data_path = Path(__file__).parent.parent / "data_goodbooks_10k"
    recommender = get_recommender(data_path)
    return recommender


@st.cache_resource
def load_mapper():
    """Load book mapper (cached)."""
    recommender = load_recommender()
    mapper = create_mapper(recommender.books_df)
    return mapper


def translate_query(query: str) -> str:
    """Translate Hebrew book names to English."""
    query_lower = query.lower().strip()

    # Check exact match
    if query_lower in HEBREW_TRANSLATIONS:
        translated = HEBREW_TRANSLATIONS[query_lower]
        st.info(f"🔄 Translated: '{query}' → '{translated}'")
        return translated

    # Check partial match
    for heb, eng in HEBREW_TRANSLATIONS.items():
        if heb in query_lower:
            translated = query.lower().replace(heb, eng)
            st.info(f"🔄 Translated: '{query}' → '{translated}'")
            return translated

    return query


def landing_page():
    """Display landing page with book input."""
    # Header
    st.markdown('<div class="main-header">📚 BookMatch</div>', unsafe_allow_html=True)
    st.markdown('<div class="tagline">Discover books you\'ll love. Find them anywhere.</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Instructions
    st.write("### How it works:")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("**1️⃣ Enter books you love**")
        st.write("Type 3-5 books you've enjoyed")
    with col2:
        st.write("**2️⃣ Get recommendations**")
        st.write("Our AI finds similar books")
    with col3:
        st.write("**3️⃣ Find & buy anywhere**")
        st.write("See all purchase options")

    st.markdown("---")

    # Show selected books
    if st.session_state.selected_books:
        st.write("### Your selected books:")
        for book in st.session_state.selected_books:
            st.markdown(
                f'<span class="selected-book-chip">📖 {book["title"]} by {book["authors"]}</span>',
                unsafe_allow_html=True
            )
        st.write("")

        # Remove book button
        if len(st.session_state.selected_books) > 0:
            book_titles = [f"{b['title']} by {b['authors']}" for b in st.session_state.selected_books]
            remove_book = st.selectbox("Remove a book:", [""] + book_titles, key="remove_select")
            if remove_book:
                idx = book_titles.index(remove_book)
                st.session_state.selected_books.pop(idx)
                st.rerun()

    # Natural language preference input
    st.write("### Describe books you love:")
    st.write("**Examples:** 'Books like Dune and The Martian' • 'Stephen King horror novels'")

    nl_input = st.text_area(
        "Tell us what you enjoy:",
        placeholder="e.g., I love dystopian books like Hunger Games, fantasy series with magic...",
        height=120,
        help="Describe books, authors, or genres you like. We'll find matches from our library."
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("🔍 Find Books", type="secondary", use_container_width=True):
            if nl_input:
                with st.spinner("Finding books you'll love..."):
                    try:
                        from preference_matcher import PreferenceMatcher
                        from llm_client import GroqClient

                        # Extract preferences
                        client = GroqClient()
                        preferences = client.extract_preferences(nl_input)

                        # Match to books
                        matcher = PreferenceMatcher(load_mapper(), load_recommender())
                        matched_books = matcher.match_preferences(preferences, limit=5)

                        if matched_books:
                            # Store suggestions for user selection
                            st.session_state.suggested_books = matched_books
                            st.success(f"✓ Found {len(matched_books)} books matching your description!")
                            st.rerun()
                        else:
                            st.info("No matches found. Try mentioning specific book titles or authors.")

                    except ValueError as e:
                        if "GROQ_API_KEY" in str(e):
                            st.error("⚠️ Groq API key not found!")
                            st.info("Please set up your API key:\n1. Get a free key at https://console.groq.com\n2. Create a .env file in the app folder\n3. Add: GROQ_API_KEY=your_key_here")
                        else:
                            st.error(f"Error: {str(e)}")
                    except Exception as e:
                        st.error(f"Error processing preferences: {str(e)}")
                        st.info("Please try describing specific books or authors you like, or use the manual search below.")
            else:
                st.warning("Please describe your preferences first!")

    with col2:
        # Keep option to manually add books
        if st.button("➕ Manual Search", use_container_width=True):
            if 'show_manual_search' not in st.session_state:
                st.session_state.show_manual_search = False
            st.session_state.show_manual_search = not st.session_state.show_manual_search
            st.rerun()

    # Show suggested books for selection
    if 'suggested_books' in st.session_state and st.session_state.suggested_books:
        st.write("---")
        st.write("### 📚 Suggested books - Select the ones you know:")
        st.write("Select books you've read or heard about to improve recommendations")

        # Display suggestions in grid
        for idx in range(0, len(st.session_state.suggested_books), 3):
            cols = st.columns(3)
            for col_idx, book in enumerate(st.session_state.suggested_books[idx:idx+3]):
                with cols[col_idx]:
                    # Smaller image
                    if book.get('image_url'):
                        st.image(book['image_url'], width=100)
                    st.write(f"**{book['title'][:35]}{'...' if len(book['title']) > 35 else ''}**")
                    st.write(f"*{book['authors'][:25]}{'...' if len(book['authors']) > 25 else ''}*")
                    st.write(f"⭐ {book['average_rating']:.1f}/5")

                    # Check if already selected
                    already_selected = any(b['book_id'] == book['book_id']
                                         for b in st.session_state.selected_books)

                    if already_selected:
                        st.success("✓ Selected")
                    else:
                        if st.button(f"➕ Select", key=f"suggest_{book['book_id']}"):
                            st.session_state.selected_books.append(book)
                            st.rerun()

        # Option to clear suggestions
        if st.button("Clear suggestions", type="secondary"):
            del st.session_state.suggested_books
            st.rerun()

    # Manual search (collapsible)
    if st.session_state.get('show_manual_search', False):
        with st.expander("🔎 Search by exact title", expanded=True):
            search_query = st.text_input(
                "Type a book title or author (English or Hebrew):",
                placeholder="e.g., Dune, The Martian, הארי פוטר",
                key="manual_search_input"
            )

            if search_query:
                with st.spinner("Searching..."):
                    # Translate if Hebrew
                    translated_query = translate_query(search_query)

                    mapper = load_mapper()
                    # Search internal dataset
                    results = mapper.search_internal(translated_query, limit=10)

                    if results:
                        st.write(f"Found {len(results)} matches:")
                        recommender = load_recommender()

                        # Display in a more compact grid - 2 columns
                        for idx in range(0, len(results), 2):
                            cols = st.columns(2)
                            for col_idx, book in enumerate(results[idx:idx+2]):
                                with cols[col_idx]:
                                    book_info = recommender.get_book_info(book['book_id'])
                                    if book_info:
                                        # Smaller image and compact layout
                                        if book_info.get('image_url'):
                                            st.image(book_info['image_url'], width=80)
                                        st.write(f"**{book_info['title'][:40]}{'...' if len(book_info['title']) > 40 else ''}**")
                                        st.write(f"*{book_info['authors'][:30]}{'...' if len(book_info['authors']) > 30 else ''}*")
                                        st.write(f"⭐ {book_info['average_rating']:.1f}/5")

                                        # Add button
                                        if st.button(f"➕ Add", key=f"manual_add_{book_info['book_id']}"):
                                            # Check if already added
                                            already_added = any(b['book_id'] == book_info['book_id']
                                                              for b in st.session_state.selected_books)
                                            if not already_added:
                                                st.session_state.selected_books.append(book_info)
                                                st.success(f"✓ Added")
                                                st.rerun()
                                            else:
                                                st.warning("Already added!")
                                        st.write("---")
                    else:
                        st.info("No matches found. Try a different search term or check the spelling.")

    st.write("")

    # Get recommendations button
    if len(st.session_state.selected_books) >= 1:
        st.write("")
        if st.button("🎯 Get Recommendations", type="primary", use_container_width=True):
            if len(st.session_state.selected_books) < 3:
                st.warning("Please select at least 3 books for better recommendations")
            else:
                st.session_state.page = 'recommendations'
                st.rerun()
    else:
        st.info("👆 Select at least 1 book to get started (3+ recommended for best results)")

    # Quick examples
    st.write("")
    st.write("**💡 Try these popular books:**")
    example_books = [
        ("The Martian", "Andy Weir"),
        ("Dune", "Frank Herbert"),
        ("Project Hail Mary", "Andy Weir"),
        ("The Hobbit", "J.R.R. Tolkien")
    ]

    cols = st.columns(len(example_books))
    for idx, (title, author) in enumerate(example_books):
        with cols[idx]:
            if st.button(f"{title}", key=f"example_{idx}"):
                # Search and add
                mapper = load_mapper()
                results = mapper.search_internal(title, limit=1)
                if results:
                    recommender = load_recommender()
                    book_info = recommender.get_book_info(results[0]['book_id'])
                    if book_info:
                        already_added = any(b['book_id'] == book_info['book_id']
                                          for b in st.session_state.selected_books)
                        if not already_added:
                            st.session_state.selected_books.append(book_info)
                            st.rerun()


def recommendations_page():
    """Display recommendations."""
    st.markdown('<div class="main-header">📚 Your Recommendations</div>', unsafe_allow_html=True)

    # Back button
    if st.button("← Back to search"):
        st.session_state.page = 'input'
        st.rerun()

    st.write("---")

    # Show selected books
    st.write("### Based on your books:")
    for book in st.session_state.selected_books:
        st.markdown(
            f'<span class="selected-book-chip">📖 {book["title"]}</span>',
            unsafe_allow_html=True
        )

    st.write("")

    # Generate recommendations
    if st.session_state.recommendations is None:
        with st.spinner("🔍 Finding books you'll love..."):
            recommender = load_recommender()
            book_ids = [b['book_id'] for b in st.session_state.selected_books]
            recommendations = recommender.recommend_cold_start(book_ids, n_recommendations=20)
            st.session_state.recommendations = recommendations

    recommendations = st.session_state.recommendations

    if not recommendations:
        st.error("Sorry, couldn't generate recommendations. Please try different books.")
        return

    st.write(f"### Here are {len(recommendations)} books we think you'll love:")
    st.write("")

    # Display recommendations in grid - 4 columns for more compact view
    cols = st.columns(4)
    for idx, book in enumerate(recommendations):
        with cols[idx % 4]:
            # Book card
            st.markdown('<div class="book-card">', unsafe_allow_html=True)

            # Cover image - smaller for compact view
            if book.get('image_url'):
                st.image(book['image_url'], width=120)

            # Title and author - truncated for space
            title_short = book["title"][:40] + '...' if len(book["title"]) > 40 else book["title"]
            author_short = book["authors"][:25] + '...' if len(book["authors"]) > 25 else book["authors"]

            st.markdown(f'<div class="book-title">{title_short}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="book-author">by {author_short}</div>', unsafe_allow_html=True)

            # Rating - compact
            st.write(f"⭐ {book['average_rating']:.1f}/5")

            # Explanation - shorter
            explanation_short = book["explanation"][:60] + '...' if len(book["explanation"]) > 60 else book["explanation"]
            st.markdown(
                f'<div class="recommendation-explanation">💡 {explanation_short}</div>',
                unsafe_allow_html=True
            )

            # Where to get it button
            if st.button("🔗 Get It", key=f"where_{book['book_id']}", use_container_width=True):
                show_fulfillment_modal(book)

            st.markdown('</div>', unsafe_allow_html=True)
            st.write("")


def show_fulfillment_modal(book):
    """Show fulfillment options in expander."""
    st.write("---")
    st.write(f"### Where to get: **{book['title']}**")

    api_client = get_api_client()
    links = api_client.get_fulfillment_links(
        book['title'],
        book['authors'],
        book.get('isbn')
    )

    col1, col2 = st.columns(2)

    with col1:
        st.write("**💰 Buy New:**")
        st.markdown(f"[Amazon]({links['amazon']})")
        st.markdown(f"[Google Books]({links['google_books']})")

        st.write("")
        st.write("**💵 Buy Used:**")
        st.markdown(f"[ThriftBooks]({links['thriftbooks']})")
        st.markdown(f"[AbeBooks]({links['abebooks']})")

    with col2:
        st.write("**📚 Library (FREE):**")
        st.markdown(f"[WorldCat - Find in your library]({links['worldcat']})")

    st.write("---")


def main():
    """Main app entry point."""
    init_session_state()

    # Route to correct page
    if st.session_state.page == 'input':
        landing_page()
    elif st.session_state.page == 'recommendations':
        recommendations_page()


if __name__ == "__main__":
    main()
