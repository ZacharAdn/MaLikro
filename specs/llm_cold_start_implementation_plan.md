# LLM-Enhanced Cold-Start Implementation Plan

## Overview
Add natural language preference input to the BookMatch app to improve cold-start recommendations. Users can describe their reading preferences instead of searching for specific book titles.

**User Choices:**
- ✅ LLM Service: **Groq** (fastest, generous free tier)
- ✅ UI Approach: **Single text area** (replace current search)
- ✅ Feature Scope: **Phased approach** - Start with Basic (Title + Author), document Enhanced and Full
- ✅ Results Display: **Auto-add top matches**

**Timeline:**
- Phase 1 (Basic): ✅ **COMPLETED** (2025-12-21)
- Phase 1.5 (Hebrew Support): ✅ **COMPLETED** (2025-12-21)
- Phase 1.6 (Smart Suggestions): ✅ **COMPLETED** (2025-12-21)
- Phase 1.7 (Similar Books): ✅ **COMPLETED** (2025-12-21)
- Phase 2 (Enhanced): Planned
- Phase 3 (Full): Planned

---

## 📊 Implementation Status

### ✅ Phase 1: COMPLETED
**Files Created:**
- ✅ `app/llm_client.py` - Groq API wrapper
- ✅ `app/preference_matcher.py` - Book matching logic
- ✅ `app/.env.example` - API key template

**Files Modified:**
- ✅ `app/main.py` - Natural language UI added
- ✅ `app/requirements.txt` - Dependencies added

### ✅ Phase 1.5: Hebrew Support - COMPLETED
**Issue Found:** Hebrew input not working - LLM doesn't recognize Hebrew book titles

**Solution:** Upgrade to Llama 3.3 70B with enhanced multilingual prompt

**Changes Implemented:**
1. ✅ Model upgrade: `llama-3.1-8b-instant` → `llama-3.3-70b-versatile`
2. ✅ Enhanced system prompt with Hebrew examples
3. ✅ Hebrew→English translation in LLM layer

**Tested & Working:** User successfully tested with "ספרי קלאסיקה כאלה כמו הזקן והים או אנה קרנינה ניגיד"

### ✅ Phase 1.6: Smart Suggestions - COMPLETED
**Issue:** Users with <3 matched books can't get recommendations

**Solution:** Show suggested books for user to select

**Changes Implemented:**
1. ✅ Modified auto-add logic to store suggestions instead
2. ✅ Added suggestion display grid (3 columns)
3. ✅ User can select books they recognize
4. ✅ Shows already-selected books as "✓ Selected"

### ✅ Phase 1.7: Similar Books Discovery - COMPLETED
**Issue:** System finds only 2 books but needs 3+ for recommendations

**Solution:** Use similarity matrix to find additional related books

**Changes Implemented:**
1. ✅ Added `_find_similar_books()` method to `PreferenceMatcher`
2. ✅ Uses recommender's `item_similarity_matrix` for similarity calculation
3. ✅ Aggregates similarity scores across multiple matched books
4. ✅ Returns top N similar books to fill suggestion list up to limit (5 books)
5. ✅ Added `include_similar` parameter to `match_preferences()`

**How it works:**
- User input: "ספרי קלאסיקה כאלה כמו הזקן והים או אנה קרנינה ניגיד"
- LLM extracts: ["The Old Man and the Sea", "Anna Karenina"]
- System matches: 2 directly matched books
- Similarity finder: Discovers 3 additional classic books similar to the matched ones
- Result: 5 total suggestions for user to select from

---

## Phase 1: Basic Implementation (Title + Author Extraction)

### Goal
Extract book titles and author names from natural language input, match using existing BookMapper.

### User Experience
```
Before: "Search for books:" [text input for exact title]

After:  "Describe books you love:" [large text area]
        Examples:
        - "Books like Dune and The Martian"
        - "I love Stephen King horror novels"
        - "Science fiction with strong characters"

        [User types] → [LLM extracts] → [Auto-adds matched books]
```

### New Files to Create

#### 1. `app/llm_client.py` (~80 lines)
**Purpose:** Groq API wrapper for preference extraction

**Key Components:**
```python
class GroqClient:
    - __init__(api_key: str)
    - extract_preferences(user_input: str) -> dict
      Returns: {
          'book_titles': ['Dune', 'The Martian'],
          'author_names': ['Stephen King']
      }
```

**Implementation Details:**
- Use Groq API endpoint: `https://api.groq.com/openai/v1/chat/completions`
- Model: `llama-3.1-8b-instant` (fast, cheap)
- JSON mode for structured output
- System prompt with extraction examples
- Error handling with fallback to empty dict

#### 2. `app/preference_matcher.py` (~100 lines)
**Purpose:** Match extracted preferences to books in dataset

**Key Components:**
```python
class PreferenceMatcher:
    - __init__(mapper: BookMapper, recommender: BookMatchRecommender)
    - match_preferences(preferences: dict, limit: int = 5) -> list
      Returns: List of book_info dicts
    - _match_book_titles(titles: list) -> list
    - _match_authors(authors: list) -> list
```

**Matching Logic:**
1. **Book titles**: Use `BookMapper.search_internal()` for each title
2. **Authors**: Search for author name in books_df, get top-rated books
3. **Deduplication**: Remove duplicates by book_id
4. **Ranking**: Sort by average_rating, take top N
5. **Limit**: Return max 5 books (auto-add limit)

#### 3. `app/.env.example` (~2 lines)
```
# Get your free API key from https://console.groq.com
GROQ_API_KEY=your_groq_api_key_here
```

### Modified Files

#### 1. `app/main.py` (lines 186-234)
**Changes:**

**REPLACE current search section (lines 186-234) with:**
```python
# Natural language preference input
st.write("### Describe books you love:")
st.write("**Examples:** 'Books like Dune and The Martian', 'Stephen King horror novels'")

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
                        # Auto-add to selected books
                        for book in matched_books:
                            already_added = any(b['book_id'] == book['book_id']
                                              for b in st.session_state.selected_books)
                            if not already_added:
                                st.session_state.selected_books.append(book)

                        st.success(f"✓ Added {len(matched_books)} books based on your preferences!")
                        st.rerun()
                    else:
                        st.info("No matches found. Try mentioning specific book titles or authors.")

                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.info("Please try describing specific books or authors you like.")
        else:
            st.warning("Please describe your preferences first!")

with col2:
    # Keep option to manually add books
    if st.button("➕ Add Specific Book", use_container_width=True):
        st.session_state.show_manual_search = True
        st.rerun()

# Manual search (collapsible)
if st.session_state.get('show_manual_search', False):
    with st.expander("🔎 Search by exact title", expanded=True):
        # [PASTE ORIGINAL SEARCH CODE HERE - lines 188-233]
        # Keep the existing search functionality for power users
```

#### 2. `app/requirements.txt`
**Add:**
```
python-dotenv>=1.0.0
groq>=0.4.0
```

### Testing Plan

**Manual Test Cases:**
1. Input: "Books like Dune and The Martian"
   - Expected: Extract both titles, find in dataset, auto-add
2. Input: "Stephen King horror novels"
   - Expected: Extract "Stephen King", find his books, auto-add top 5
3. Input: "I love fantasy"
   - Expected: No specific titles/authors, show helpful message
4. API failure: Disconnect internet
   - Expected: Show error message gracefully

---

## Phase 2: Enhanced Implementation (+ Genre Matching)

### Additional Features
Extract and match genres from user input.

### New Components

#### 1. Update `app/llm_client.py` (+20 lines)
**Add to extraction:**
```python
Returns: {
    'book_titles': [...],
    'author_names': [...],
    'genres': ['fantasy', 'sci-fi', 'dystopian', 'horror', 'romance', 'mystery']
}
```

**Enhanced system prompt:**
- Include genre extraction examples
- Map to standard genre terms

#### 2. Update `app/preference_matcher.py` (+60 lines)
**New method:**
```python
def _match_genres(self, genres: list) -> list:
    """Match genres to books via tags"""
    # Load tags.csv and book_tags.csv
    # Map genre names to tag_ids
    # Find books with those tags
    # Sort by popularity/rating
    # Return top matches
```

**Genre Mapping:**
- Input: "sci-fi" → Tags: "science-fiction", "sci-fi", "scifi"
- Input: "fantasy" → Tags: "fantasy", "high-fantasy", "modern-fantasy"
- Input: "dystopian" → Tags: "dystopian", "dystopia"

**Data Loading:**
- Add to `__init__`: Load tags.csv and book_tags.csv
- Create genre→tag mapping dictionary
- Cache for performance

#### 3. Update `app/main.py` (+10 lines)
**Better examples:**
```python
st.write("**Examples:**")
st.write("- 'Books like Dune and The Martian'")
st.write("- 'Stephen King horror novels'")
st.write("- 'Fantasy with magic schools'")  # NEW
st.write("- 'Dystopian YA books'")  # NEW
```

### Testing Plan

**Additional Test Cases:**
1. Input: "I love dystopian YA books"
   - Expected: Extract genre "dystopian" + "young-adult", find tagged books
2. Input: "Fantasy with magic schools like Harry Potter"
   - Expected: Extract "Harry Potter" + genre "fantasy", combine results
3. Input: "Sci-fi like Isaac Asimov"
   - Expected: Extract author + genre, prioritize author matches

---

## Phase 3: Full Implementation (+ Themes/Mood)

### Additional Features
Extract themes (magic, dragons, time-travel) and mood (dark, uplifting).

### New Components

#### 1. Update `app/llm_client.py` (+30 lines)
**Full extraction:**
```python
Returns: {
    'book_titles': [...],
    'author_names': [...],
    'genres': [...],
    'themes': ['magic', 'school', 'dragons', 'time-travel', 'dystopia'],
    'mood': ['dark', 'uplifting', 'funny', 'serious']
}
```

#### 2. Update `app/preference_matcher.py` (+80 lines)
**New methods:**
```python
def _match_themes(self, themes: list) -> list:
    """Match themes to books via tags"""
    # Similar to genre matching
    # Search for theme-related tags

def _match_mood(self, mood: list) -> list:
    """Match mood to books"""
    # Map mood to genre/tag characteristics
    # dark → horror, thriller
    # uplifting → inspirational, feel-good
```

**Smart Ranking:**
- Combine scores from all match types
- Weight: exact title (1.0) > author (0.8) > genre (0.6) > theme (0.4)
- Diversify results (don't return all from one source)

#### 3. Update UI for clarity
**Show what was extracted:**
```python
if matched_books:
    st.info(f"Found: {', '.join(preferences.get('book_titles', []))} | "
            f"Genres: {', '.join(preferences.get('genres', []))}")
    st.success(f"✓ Added {len(matched_books)} books!")
```

---

## Technical Architecture

### Data Flow
```
User Input: "dystopian books like Hunger Games"
    ↓
[GroqClient.extract_preferences()]
    ↓
{
    'book_titles': ['The Hunger Games'],
    'author_names': [],
    'genres': ['dystopian']  # (Phase 2)
}
    ↓
[PreferenceMatcher.match_preferences()]
    ├─→ _match_book_titles() → BookMapper.search_internal()
    ├─→ _match_authors() → Search books_df
    └─→ _match_genres() → Query book_tags (Phase 2)
    ↓
Ranked list of 5 books
    ↓
Auto-add to st.session_state.selected_books
    ↓
User clicks "Get Recommendations" (existing flow)
```

### Error Handling
1. **API Key Missing**: Show setup instructions
2. **API Error**: Graceful message, suggest manual search
3. **No Matches**: Suggest refining description
4. **Rate Limit**: Cache common queries, show helpful message

### Performance
- **LLM Call**: ~500ms (Groq is very fast)
- **Book Matching**: ~50ms (in-memory operations)
- **Total**: <1 second (excellent UX)

---

## Critical Files Reference

### Files to Create (Phase 1)
1. `c:\Users\zach9\OneDrive\Documents\Programm\MaLikro\app\llm_client.py`
2. `c:\Users\zach9\OneDrive\Documents\Programm\MaLikro\app\preference_matcher.py`
3. `c:\Users\zach9\OneDrive\Documents\Programm\MaLikro\app\.env.example`

### Files to Modify (Phase 1)
1. `c:\Users\zach9\OneDrive\Documents\Programm\MaLikro\app\main.py` (lines 186-234)
2. `c:\Users\zach9\OneDrive\Documents\Programm\MaLikro\app\requirements.txt`

### Files to Reference (Read-only)
1. `c:\Users\zach9\OneDrive\Documents\Programm\MaLikro\app\book_mapper.py` - Existing search logic
2. `c:\Users\zach9\OneDrive\Documents\Programm\MaLikro\app\recommender.py` - Get book info
3. `c:\Users\zach9\OneDrive\Documents\Programm\MaLikro\data_goodbooks_10k\tags.csv` - Genre tags (Phase 2)
4. `c:\Users\zach9\OneDrive\Documents\Programm\MaLikro\data_goodbooks_10k\book_tags.csv` - Book-tag mapping (Phase 2)

---

## Implementation Checklist

### Phase 1: Basic (3-4 hours) ✅ COMPLETED
- [x] Get Groq API key from console.groq.com
- [x] Create `llm_client.py` with basic extraction
- [x] Create `preference_matcher.py` with title/author matching
- [x] Create `.env.example` file
- [x] Update `main.py` with new UI
- [x] Update `requirements.txt`
- [x] Test with 5 example inputs
- [x] Verify auto-add works correctly

### Phase 1.5: Hebrew Support (15 min) ✅ COMPLETED
- [x] Upgrade model to `llama-3.3-70b-versatile`
- [x] Add Hebrew examples to system prompt
- [x] Test with Hebrew input
- [x] Verify translation works correctly

### Phase 1.6: Smart Suggestions (10 min) ✅ COMPLETED
- [x] Change auto-add to suggestion storage
- [x] Display suggestions in grid format
- [x] Add select buttons for each suggestion
- [x] Show "✓ Selected" for already-selected books
- [x] Add "Clear suggestions" button

### Phase 2: Enhanced (+1 day)
- [ ] Update LLM prompt for genre extraction
- [ ] Load tags.csv and book_tags.csv
- [ ] Create genre mapping dictionary
- [ ] Implement `_match_genres()` method
- [ ] Test genre matching with 5 examples
- [ ] Update UI examples

### Phase 3: Full (+1 day)
- [ ] Update LLM prompt for themes/mood
- [ ] Implement `_match_themes()` method
- [ ] Implement `_match_mood()` method
- [ ] Add smart ranking/weighting
- [ ] Show extracted preferences in UI
- [ ] Comprehensive testing with 10+ examples

---

## Groq API Setup

### Getting Started
1. Sign up: https://console.groq.com
2. Navigate to API Keys section
3. Create new key
4. Copy to `.env` file: `GROQ_API_KEY=gsk_...`

### API Call Example
```python
import os
import requests
from dotenv import load_dotenv

load_dotenv()

response = requests.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}",
        "Content-Type": "application/json"
    },
    json={
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": "Extract book titles and authors from text. Return JSON."},
            {"role": "user", "content": "I love Dune and The Martian"}
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.3,
        "max_tokens": 200
    }
)

data = response.json()
```

### Cost Estimate (Free Tier)
- Free: 30 requests/minute, 14,400/day
- Cost if scaling: ~$0.02 per 1000 queries
- **Phase 1 with 100 users/day: FREE**

---

## Success Criteria

### Phase 1 (Basic)
- ✅ Users can describe preferences in natural language
- ✅ System extracts book titles and authors accurately (>80%)
- ✅ Matched books auto-added to selection
- ✅ Response time <2 seconds
- ✅ Graceful error handling

### Phase 2 (Enhanced)
- ✅ Genre extraction works for common genres
- ✅ Genre matching returns relevant books
- ✅ Combined title + genre queries work well

### Phase 3 (Full)
- ✅ Theme and mood extraction functional
- ✅ Smart ranking combines all signals
- ✅ Diverse recommendations (not all from one match type)

---

## Future Enhancements (Post-MVP)

1. **Conversation**: Multi-turn refinement ("too dark, lighter tone?")
2. **Preference Memory**: Save extracted preferences to user profile
3. **Better Prompts**: Fine-tune extraction accuracy with more examples
4. **Caching**: Cache common queries for instant responses
5. **Feedback Loop**: Learn from which matched books users actually select
6. **Multilingual**: Support Hebrew input natively
7. **Hybrid**: Combine LLM-extracted preferences with collaborative filtering earlier in flow

---

## Risk Mitigation

**Risk: Groq API downtime**
- Mitigation: Fallback to manual search, show friendly message

**Risk: Poor extraction accuracy**
- Mitigation: Show what was extracted, let user refine

**Risk: No matches found**
- Mitigation: Suggest popular books or prompt for specific titles

**Risk: API key exposure**
- Mitigation: Use .env file, add .env to .gitignore

**Risk: Rate limiting**
- Mitigation: Free tier is generous; if hit, implement client-side throttling
