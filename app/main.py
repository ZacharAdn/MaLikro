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
    .book-detail-section {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .fulfillment-category {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .fulfillment-link {
        display: block;
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        background: #fff;
        border: 1px solid #ddd;
        border-radius: 5px;
        text-decoration: none;
        color: #1f1f1f;
        transition: all 0.2s;
    }
    .fulfillment-link:hover {
        background: #f0f0f0;
        border-color: #1f77b4;
    }
    .genre-tag {
        display: inline-block;
        background: #e3f2fd;
        color: #1976d2;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        margin: 0.2rem;
        font-size: 0.8rem;
    }
    .description-text {
        color: #333;
        line-height: 1.6;
        font-size: 0.95rem;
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
    if 'selected_book_detail' not in st.session_state:
        st.session_state.selected_book_detail = None
    if 'click_tracking' not in st.session_state:
        st.session_state.click_tracking = {
            'searches': 0,
            'recommendations_generated': 0,
            'books_viewed': 0,
            'fulfillment_clicks': {}
        }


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
    # Check URL parameters for shared books
    query_params = st.query_params
    if 'books' in query_params and not st.session_state.selected_books:
        book_ids_str = query_params.get('books', '')
        if book_ids_str:
            try:
                book_ids = [int(bid) for bid in book_ids_str.split(',')]
                recommender = load_recommender()
                # Load the shared books
                for book_id in book_ids:
                    book_info = recommender.get_book_info(book_id)
                    if book_info:
                        st.session_state.selected_books.append(book_info)
                if st.session_state.selected_books:
                    st.info(f"✨ Loaded {len(st.session_state.selected_books)} shared books!")
            except Exception as e:
                st.warning("Could not load shared books.")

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

    # Book search
    st.write("### Search for books:")
    search_query = st.text_input(
        "Type a book title or author (English or Hebrew):",
        placeholder="e.g., Dune, The Martian, הארי פוטר"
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
                                if st.button(f"➕ Add", key=f"add_{book_info['book_id']}"):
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
            recommendations = recommender.recommend_cold_start(book_ids, n_recommendations=30)
            st.session_state.recommendations = recommendations
            st.session_state.click_tracking['recommendations_generated'] += 1

    recommendations = st.session_state.recommendations

    if not recommendations:
        st.error("Sorry, couldn't generate recommendations. Please try different books.")
        return

    # Filters and sorting
    st.write("### 🎯 Refine Your Results:")
    col1, col2, col3 = st.columns(3)

    with col1:
        sort_option = st.selectbox(
            "Sort by:",
            ["Best Match", "Highest Rated", "Most Popular", "Hidden Gems"],
            key="sort_option"
        )

    with col2:
        min_rating = st.slider(
            "Minimum Rating:",
            min_value=0.0,
            max_value=5.0,
            value=3.5,
            step=0.5,
            key="min_rating"
        )

    with col3:
        num_to_show = st.selectbox(
            "Number to show:",
            [10, 20, 30],
            index=1,
            key="num_to_show"
        )

    # Apply filters
    filtered_recs = [r for r in recommendations if r['average_rating'] >= min_rating]

    # Apply sorting
    if sort_option == "Highest Rated":
        filtered_recs = sorted(filtered_recs, key=lambda x: x['average_rating'], reverse=True)
    elif sort_option == "Most Popular":
        filtered_recs = sorted(filtered_recs, key=lambda x: x.get('ratings_count', 0), reverse=True)
    elif sort_option == "Hidden Gems":
        # Books with high rating but fewer reviews
        filtered_recs = sorted(filtered_recs, key=lambda x: (x['average_rating'], -x.get('ratings_count', 0)), reverse=True)
    # "Best Match" keeps original order

    # Limit number of results
    filtered_recs = filtered_recs[:num_to_show]

    if not filtered_recs:
        st.warning("No books match your filters. Try adjusting the minimum rating.")
        return

    st.write(f"### Showing {len(filtered_recs)} books:")

    # Share functionality
    col_share1, col_share2 = st.columns([4, 1])
    with col_share2:
        if st.button("📤 Share", key="share_btn"):
            # Generate shareable link with book IDs
            book_ids = [b['book_id'] for b in st.session_state.selected_books]
            share_url = f"http://localhost:8501/?books={','.join(map(str, book_ids))}"
            st.session_state.show_share_modal = True

    # Show share modal
    if st.session_state.get('show_share_modal'):
        with st.expander("📤 Share Your Recommendations", expanded=True):
            st.write("**Copy this link to share your book selections with friends:**")
            book_ids = [b['book_id'] for b in st.session_state.selected_books]
            share_url = f"http://localhost:8501/?books={','.join(map(str, book_ids))}"
            st.code(share_url, language=None)

            st.write("**Or share on social media:**")
            book_titles = ", ".join([b['title'] for b in st.session_state.selected_books[:3]])
            tweet_text = f"Check out my book recommendations on BookMatch! Based on: {book_titles}..."
            twitter_url = f"https://twitter.com/intent/tweet?text={tweet_text.replace(' ', '%20')}"
            reddit_url = f"https://reddit.com/submit?title=My%20Book%20Recommendations&url={share_url}"

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"[📱 Twitter]({twitter_url})")
            with col2:
                st.markdown(f"[🔴 Reddit]({reddit_url})")
            with col3:
                if st.button("✕ Close"):
                    st.session_state.show_share_modal = False
                    st.rerun()

    st.write("")

    # Display recommendations in grid - 4 columns for more compact view
    cols = st.columns(4)
    for idx, book in enumerate(filtered_recs):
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
            if st.button("🔗 View Details", key=f"where_{book['book_id']}", use_container_width=True):
                st.session_state.selected_book_detail = book
                st.session_state.page = 'book_detail'
                st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)
            st.write("")


def track_click(link_type: str, book_title: str):
    """Track fulfillment link clicks."""
    key = f"{link_type}_{book_title}"
    if key not in st.session_state.click_tracking['fulfillment_clicks']:
        st.session_state.click_tracking['fulfillment_clicks'][key] = 0
    st.session_state.click_tracking['fulfillment_clicks'][key] += 1


def show_book_detail_page(book):
    """Show comprehensive book detail page with fulfillment options."""
    st.session_state.click_tracking['books_viewed'] += 1

    # Header
    st.markdown('<div class="main-header">📖 Book Details</div>', unsafe_allow_html=True)

    # Back button
    col1, col2 = st.columns([1, 5])
    with col1:
        if st.button("← Back"):
            st.session_state.page = 'recommendations'
            st.session_state.selected_book_detail = None
            st.rerun()

    st.write("---")

    # Book information section
    col_img, col_info = st.columns([1, 2])

    with col_img:
        # Cover image
        if book.get('image_url'):
            st.image(book['image_url'], width=200)

    with col_info:
        # Title and author
        st.markdown(f'<h2 style="color: #1f1f1f; margin-bottom: 0;">{book["title"]}</h2>', unsafe_allow_html=True)
        st.markdown(f'<p style="color: #666; font-size: 1.1rem; font-style: italic;">by {book["authors"]}</p>', unsafe_allow_html=True)

        # Rating
        st.write(f"⭐ **{book['average_rating']:.1f}/5** ({book.get('ratings_count', 0):,} ratings)")

        # Why recommended
        if book.get('explanation'):
            st.markdown(
                f'<div class="recommendation-explanation"><strong>💡 Why recommended:</strong><br>{book["explanation"]}</div>',
                unsafe_allow_html=True
            )

    st.write("")

    # Fetch enhanced metadata
    with st.spinner("Loading book details..."):
        api_client = get_api_client()
        metadata = api_client.get_enhanced_metadata(book['title'], book['authors'])

    # Description section
    st.markdown('<div class="book-detail-section">', unsafe_allow_html=True)
    st.write("### 📝 Description")
    description = metadata.get('description', 'No description available.')
    # Truncate very long descriptions
    if len(description) > 800:
        description = description[:800] + '...'
    st.markdown(f'<p class="description-text">{description}</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Genres and publication info
    if metadata.get('genres') or metadata.get('publication_year'):
        col1, col2 = st.columns([2, 1])

        with col1:
            if metadata.get('genres'):
                st.write("**Genres:**")
                for genre in metadata['genres']:
                    st.markdown(f'<span class="genre-tag">{genre}</span>', unsafe_allow_html=True)

        with col2:
            if metadata.get('publication_year'):
                st.write(f"**Published:** {metadata['publication_year']}")

    st.write("")
    st.write("---")
    st.write("")

    # Fulfillment options
    st.markdown('<h2 style="color: #1f1f1f; text-align: center;">📚 Where to Get This Book</h2>', unsafe_allow_html=True)
    st.write("")

    links = api_client.get_fulfillment_links(
        book['title'],
        book['authors'],
        book.get('isbn')
    )

    # Create three columns for different types
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="fulfillment-category">', unsafe_allow_html=True)
        st.write("### 💰 Buy New")
        st.write("Support authors and publishers")
        st.write("")

        if st.button("🛒 Amazon", key="btn_amazon", use_container_width=True):
            track_click('amazon', book['title'])
            st.markdown(f'<meta http-equiv="refresh" content="0;url={links["amazon"]}">', unsafe_allow_html=True)
            st.success("Opening Amazon...")

        if st.button("📖 Google Books", key="btn_google", use_container_width=True):
            track_click('google_books', book['title'])
            st.markdown(f'[Click here if not redirected]({links["google_books"]})')
            st.success("Opening Google Books...")

        if st.button("📚 Bookshop.org", key="btn_bookshop", use_container_width=True):
            track_click('bookshop', book['title'])
            st.markdown(f'[Click here if not redirected]({links["bookshop"]})')
            st.success("Opening Bookshop.org...")
            st.caption("Supports independent bookstores!")

        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="fulfillment-category">', unsafe_allow_html=True)
        st.write("### 💵 Buy Used / Library")
        st.write("Save money or borrow for free")
        st.write("")

        if st.button("📚 WorldCat (Library)", key="btn_worldcat", use_container_width=True):
            track_click('worldcat', book['title'])
            st.markdown(f'[Click here if not redirected]({links["worldcat"]})')
            st.success("Finding in libraries...")
            st.caption("FREE - Find at your local library")

        if st.button("💵 ThriftBooks", key="btn_thrift", use_container_width=True):
            track_click('thriftbooks', book['title'])
            st.markdown(f'[Click here if not redirected]({links["thriftbooks"]})')
            st.success("Opening ThriftBooks...")

        if st.button("📕 AbeBooks", key="btn_abe", use_container_width=True):
            track_click('abebooks', book['title'])
            st.markdown(f'[Click here if not redirected]({links["abebooks"]})')
            st.success("Opening AbeBooks...")

        if st.button("🌍 Better World Books", key="btn_bwb", use_container_width=True):
            track_click('betterworldbooks', book['title'])
            st.markdown(f'[Click here if not redirected]({links["betterworldbooks"]})')
            st.success("Opening Better World Books...")
            st.caption("Supports literacy programs!")

        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="fulfillment-category">', unsafe_allow_html=True)
        st.write("### 📱 Digital / Audio")
        st.write("Instant access on your device")
        st.write("")

        if st.button("📱 Kindle", key="btn_kindle", use_container_width=True):
            track_click('kindle', book['title'])
            st.markdown(f'[Click here if not redirected]({links["kindle"]})')
            st.success("Opening Kindle Store...")

        if st.button("🍎 Apple Books", key="btn_apple", use_container_width=True):
            track_click('apple_books', book['title'])
            st.markdown(f'[Click here if not redirected]({links["apple_books"]})')
            st.success("Opening Apple Books...")

        if st.button("🎧 Audible", key="btn_audible", use_container_width=True):
            track_click('audible', book['title'])
            st.markdown(f'[Click here if not redirected]({links["audible"]})')
            st.success("Opening Audible...")

        if st.button("🎧 Libro.fm", key="btn_libro", use_container_width=True):
            track_click('librofm', book['title'])
            st.markdown(f'[Click here if not redirected]({links["librofm"]})')
            st.success("Opening Libro.fm...")
            st.caption("Supports local bookstores!")

        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.write("---")

    # Analytics summary (for debugging - can hide in production)
    with st.expander("📊 Click Analytics (Debug)"):
        st.write("**Session Statistics:**")
        st.write(f"- Books viewed: {st.session_state.click_tracking['books_viewed']}")
        st.write(f"- Total fulfillment clicks: {sum(st.session_state.click_tracking['fulfillment_clicks'].values())}")
        if st.session_state.click_tracking['fulfillment_clicks']:
            st.write("**Clicks by source:**")
            for key, count in st.session_state.click_tracking['fulfillment_clicks'].items():
                st.write(f"  - {key}: {count}")


def main():
    """Main app entry point."""
    init_session_state()

    # Route to correct page
    if st.session_state.page == 'input':
        landing_page()
    elif st.session_state.page == 'recommendations':
        recommendations_page()
    elif st.session_state.page == 'book_detail':
        if st.session_state.selected_book_detail:
            show_book_detail_page(st.session_state.selected_book_detail)
        else:
            st.session_state.page = 'recommendations'
            st.rerun()


if __name__ == "__main__":
    main()
