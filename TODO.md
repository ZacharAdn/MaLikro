# BookMatch - Development Roadmap

**Project:** BookMatch - Book Recommendation & Fulfillment Platform
**Start Date:** 2025-11-11
**Target Launch:** Week 3-4

---

## Milestone 1: Validation & Foundation (Week 0-1)
**Goal:** Validate demand and set up technical foundation

### Phase 1.1: Demand Validation (Days 1-3)
- [ ] **Create landing page**
  - [ ] Write compelling copy: "Discover books you'll love. Find them anywhere."
  - [ ] Add hero section with value proposition
  - [ ] Add email signup form (Mailchimp/ConvertKit)
  - [ ] Add social proof placeholder
  - [ ] Deploy to free hosting (Vercel/Netlify)
  - [ ] **Target:** Get 50 email signups in 3 days
  - [ ] **Decision point:** If <20 signups, reassess problem validity

- [ ] **Share landing page**
  - [ ] Post to r/books with title: "Built a tool to find your next book - feedback?"
  - [ ] Post to r/suggestmeabook
  - [ ] Share with 10 book-loving friends
  - [ ] Track: clicks, signups, feedback

### Phase 1.2: Technical Spike (Days 2-4)
- [ ] **Test Google Books API**
  - [ ] Sign up for API key
  - [ ] Test book search endpoint
  - [ ] Test book details endpoint
  - [ ] Verify rate limits (1000 requests/day free)
  - [ ] Write test script: search for "Dune" and get details

- [ ] **Test Open Library API**
  - [ ] Test book search: `/search.json?q=dune`
  - [ ] Test book details: `/works/OL27482W.json`
  - [ ] Test cover images: `covers.openlibrary.org`
  - [ ] Compare data quality with Google Books
  - [ ] Decide which to use as primary

- [ ] **Test Amazon Affiliate Program**
  - [ ] Sign up for Amazon Associates
  - [ ] Get affiliate ID
  - [ ] Generate test book link
  - [ ] Test link tracking in dashboard
  - [ ] Document link format: `amazon.com/dp/{ISBN}?tag={YOUR_ID}`

- [ ] **Set up development environment**
  - [ ] Activate virtual environment: `source book_recommendation_venv/bin/activate`
  - [ ] Install additional packages: `pip install streamlit requests httpx`
  - [ ] Create project structure:
    ```
    app/
    ├── main.py (Streamlit app)
    ├── recommender.py (ML integration)
    ├── book_api.py (API calls)
    └── config.py (API keys)
    ```

### Phase 1.3: Design Mockups (Days 3-5)
- [ ] **Sketch UI flows (Figma/Paper)**
  - [ ] Landing page mockup
  - [ ] Book input screen (search interface)
  - [ ] Recommendations grid (20 books)
  - [ ] Book detail modal (with fulfillment options)

- [ ] **Create sample data**
  - [ ] List 20 popular books for demo
  - [ ] Get book covers from Open Library
  - [ ] Mock recommendation explanations
  - [ ] Test responsive layout (mobile/desktop)

### Milestone 1 Deliverables:
- ✅ Landing page live with 50+ email signups
- ✅ All APIs tested and working
- ✅ Development environment ready
- ✅ UI mockups approved
- ✅ Decision: GO/NO-GO for building

---

## Milestone 2: Core MVP (Week 1-2) ✅ **COMPLETE**
**Goal:** Working recommendation engine with basic UI

### Phase 2.1: Backend Integration (Days 1-3) ✅ **DONE**
- [x] **Integrate existing ML code**
  - [x] Copy `code/models/corrected_implementation.py` to `app/recommender.py`
  - [x] Test cold-start recommendation function
  - [x] Simplify interface: `get_recommendations(book_ids: list) -> list`
  - [x] Add error handling for missing books
  - [x] Test with 5 sample books from goodbooks-10k dataset

- [x] **Build book search API wrapper**
  - [x] Create `book_api.py` with search function
  - [x] Implement: `search_books(query: str) -> list`
  - [x] Implement: `get_book_details(book_id: str) -> dict`
  - [x] Add caching (simple dict cache for session)
  - [x] Handle API rate limits gracefully
  - [x] Add fallback if API fails

- [x] **Map external books to internal dataset**
  - [x] Create mapping function: external book → goodbooks-10k book_id
  - [x] Use fuzzy matching on title + author
  - [x] Handle books not in dataset (graceful degradation)
  - [x] Test with 10 popular books

### Phase 2.2: Streamlit UI (Days 3-5) ✅ **DONE**
- [x] **Build landing page**
  - [x] Hero section with tagline
  - [x] Book search box (text input)
  - [x] "Try these examples" buttons (clickable pre-filled books)
  - [x] Add instructions: "Enter 3-5 books you loved"

- [x] **Build book input interface**
  - [x] Text input with search button
  - [x] Display search results with covers
  - [x] Allow selecting 3-5 books (checkboxes)
  - [x] Show selected books as chips/tags
  - [x] Add "Get Recommendations" button
  - [x] Add loading spinner during search

- [x] **Build recommendations display**
  - [x] Grid layout (4 columns on desktop, 2 on mobile)
  - [x] Book cards with:
    - [x] Cover image
    - [x] Title + Author
    - [x] Star rating (from dataset)
    - [x] "Why: Readers who loved [X] also loved this"
    - [x] [View Details] button
  - [x] Add "Load More" button (show 10, then 20)
  - [x] Handle empty results gracefully

- [x] **Session state management**
  - [x] Store selected books in `st.session_state`
  - [x] Store recommendations in session
  - [x] Allow going back to edit selected books
  - [x] Persist state during app reruns

### Phase 2.3: Testing & Deployment (Days 5-7) ✅ **DONE**
- [x] **Local testing**
  - [x] Test with 10 different book combinations
  - [x] Test edge cases: 1 book, 10 books, unknown books
  - [x] Test on mobile browser
  - [x] Fix bugs and UI issues

- [x] **UI/UX Improvements** (Added based on feedback)
  - [x] Fix text contrast (dark text on light backgrounds)
  - [x] Add Hebrew translation support
  - [x] Reduce image sizes for better overview
  - [x] Change to 4-column grid for recommendations
  - [x] Add compact 2-column search results

- [ ] **Deploy to Streamlit Cloud** (NEXT STEP)
  - [ ] Create GitHub repo
  - [ ] Push code to main branch
  - [ ] Connect Streamlit Cloud to repo
  - [ ] Add API keys as secrets
  - [ ] Deploy and test live URL
  - [ ] Custom domain (if ready): bookmatch.app

- [ ] **Get first users** (AFTER DEPLOYMENT)
  - [ ] Email all landing page signups
  - [ ] Share with 10 friends
  - [ ] Post to r/books: "I built this book recommendation tool - try it out!"
  - [ ] Collect feedback via Google Form

### Milestone 2 Deliverables:
- ✅ Live app at localhost (ready for deployment)
- ✅ Users can input books and get 20 recommendations
- ✅ Hebrew translation support
- ✅ Compact UI with 4-column grid
- ✅ All local testing complete
- [ ] 50+ people test it (after deployment)
- [ ] Feedback collected and prioritized (after deployment)
- [ ] Decision: Continue to Milestone 3 or pivot (after user testing)

---

## Milestone 3: Fulfillment Integration (Week 2-3) ✅ **COMPLETE**
**Goal:** Add "Where to Get It" - the killer feature

### Phase 3.1: Book Detail Page (Days 1-2) ✅ **DONE**
- [x] **Create book detail modal/page**
  - [x] Triggered when clicking book card
  - [x] Display: cover, title, author, description, rating
  - [x] Show recommendation explanation prominently
  - [x] Add back button to recommendations
  - [x] Make responsive (full-screen on mobile)

- [x] **Fetch extended book metadata**
  - [x] Get description from Open Library API
  - [x] Get publication year, genre tags
  - [x] Get ISBN if available
  - [x] Get average rating and count
  - [x] Cache results (avoid repeated API calls)

### Phase 3.2: Basic Fulfillment Links (Days 2-4) ✅ **DONE**
- [x] **Amazon integration**
  - [x] Generate Amazon search link: `amazon.com/s?k={title}+{author}`
  - [x] Or direct link if ISBN available: `amazon.com/dp/{ISBN}`
  - [x] Add affiliate tag: `?tag={YOUR_AFFILIATE_ID}`
  - [x] Style as primary CTA button
  - [x] Track clicks (simple counter in session state)

- [x] **Google Books link**
  - [x] Link to Google Books preview/purchase
  - [x] Format: `books.google.com/books?id={google_books_id}`
  - [x] Show as secondary option
  - [x] Add icon for digital/ebook

- [x] **Static library link**
  - [x] Generic link: "Check your local library"
  - [x] Link to WorldCat: `worldcat.org/search?q={title}+{author}`
  - [x] Add copy saying: "Enter your zip code to find nearby libraries"
  - [x] Note: Real library API in Phase 3.3

- [x] **Display fulfillment options**
  - [x] Section titled: "GET THIS BOOK:"
  - [x] Group by type: Buy New | Digital | Library
  - [x] Each option shows: Source, Price (if known), Action button
  - [x] Mobile-optimized buttons

### Phase 3.3: Enhanced Fulfillment (Days 4-6) ✅ **DONE**
- [x] **Used book sites**
  - [x] ThriftBooks search link: `thriftbooks.com/browse/?b.search={ISBN/title}`
  - [x] AbeBooks link: `abebooks.com/servlet/SearchResults?kn={title}+{author}`
  - [x] Better World Books link (supports literacy)
  - [x] Add "Buy Used" section with these options

- [x] **Digital/Audiobook links**
  - [x] Kindle store link (within Amazon)
  - [x] Apple Books link: `books.apple.com/search?term={title}`
  - [x] Audible link: `audible.com/search?keywords={title}`
  - [x] Libro.fm link (supports local bookstores)
  - [x] Bookshop.org link (supports independent bookstores)

- [ ] **Library API (pilot - optional)** - SKIPPED FOR MS3
  - [ ] Research local library API (if available in your city)
  - [ ] Test integration with single library system
  - [ ] Show real-time availability: "Available now" / "2 copies on hold"
  - [ ] Add "Reserve Online" button if API supports it
  - [ ] Note: Expand to more libraries later (MS4+)

### Phase 3.4: Analytics & Refinement (Days 6-7) ✅ **DONE**
- [x] **Analytics setup**
  - [x] Track events in session state:
    - Searches performed
    - Recommendations generated
    - Book detail pages viewed
    - Fulfillment link clicked (by type)
  - [x] Create simple analytics dashboard (debug panel)

- [x] **Recommendation Refinement**
  - [x] Rating filter slider (0.0-5.0)
  - [x] Sorting options: Best Match, Highest Rated, Most Popular, Hidden Gems
  - [x] Display limit selector: 10/20/30 books
  - [x] Real-time filtering

- [x] **Share Functionality**
  - [x] Generate shareable URL with book IDs
  - [x] URL parameter handling (auto-load shared books)
  - [x] Social media share buttons (Twitter, Reddit)

### Milestone 3 Deliverables:
- ✅ Book detail page with full metadata (**DONE**)
- ✅ 11 fulfillment options per book (**EXCEEDED: was 5-7, delivered 11**)
- ✅ Amazon affiliate links ready (can add tag)
- ✅ Analytics tracking implemented (**DONE**)
- ✅ Recommendation refinement added (**BONUS FEATURE**)
- ✅ Share functionality added (**BONUS FEATURE**)

---

## Milestone 4: Polish, Launch & Iterate (Week 3-4)
**Goal:** Public launch and product-market fit validation

### Phase 4.1: UI/UX Polish (Days 1-2)
- [ ] **Visual improvements**
  - [ ] Better typography (readable fonts)
  - [ ] Color scheme (professional but friendly)
  - [ ] Consistent button styles
  - [ ] Better book card design (shadows, hover effects)
  - [ ] Add book cover placeholders for missing images
  - [ ] Loading states for all async operations

- [ ] **Mobile optimization**
  - [ ] Test on iPhone and Android
  - [ ] Fix layout issues on small screens
  - [ ] Optimize touch targets (buttons, cards)
  - [ ] Test in Chrome mobile, Safari mobile
  - [ ] Ensure fast load times (<3 seconds)

- [ ] **Error handling**
  - [ ] Friendly messages for API failures
  - [ ] Graceful degradation if book not found
  - [ ] "Try different books" suggestion if no recs
  - [ ] Contact/feedback form for issues
  - [ ] Add error logging (Sentry or similar)

- [ ] **Add trust signals**
  - [ ] "Powered by AI" badge
  - [ ] "X recommendations generated" counter (live)
  - [ ] "X books available" stat
  - [ ] Example book searches on landing page
  - [ ] Optional: Testimonial section (after collecting feedback)

### Phase 4.2: Feature Additions (Days 2-4)
- [ ] **Better explanations**
  - [ ] For each recommendation, show:
    - "Readers who loved [Your Book] also loved this"
    - "Similar themes: [themes]"
    - "X% match confidence"
  - [ ] Add "Why this recommendation?" tooltip/modal
  - [ ] Show which input book triggered each rec

- [ ] **Recommendation refinement**
  - [ ] Add filter: Sort by highest rated | Hidden gems | Similar genre
  - [ ] Allow removing books from input list and re-generating
  - [ ] "Get 10 more recommendations" button
  - [ ] "Not interested" option (hides book from results)
  - [ ] Save refinements in session state

- [ ] **Share functionality**
  - [ ] "Share my recommendations" button
  - [ ] Generate shareable link with selected books
  - [ ] Example: `bookmatch.app?books=dune,neuromancer,foundation`
  - [ ] Pre-populate book input from URL params
  - [ ] Add social share buttons (Twitter, Reddit)

- [ ] **Optional: Simple accounts (if time allows)**
  - [ ] Email/password signup (Streamlit Auth or Firebase)
  - [ ] Save recommendations to "My List"
  - [ ] Mark as "Want to Read" / "Finished"
  - [ ] Rate books to improve future recs
  - [ ] Note: Only add if users explicitly request it

### Phase 4.3: Launch Preparation (Days 4-5)
- [ ] **Create launch assets**
  - [ ] Demo video/GIF (30 seconds)
  - [ ] Screenshot of recommendations page
  - [ ] Screenshot of book detail page
  - [ ] Write launch post (Reddit, Twitter)
  - [ ] Prepare responses to common questions

- [ ] **Set up monitoring**
  - [ ] Uptime monitoring (UptimeRobot - free)
  - [ ] Error alerts (email when app crashes)
  - [ ] Daily analytics summary (users, clicks, revenue)
  - [ ] Set up feedback email: feedback@bookmatch.app

- [ ] **Performance optimization**
  - [ ] Cache book search results (1 hour)
  - [ ] Cache recommendation results (per session)
  - [ ] Optimize image loading (lazy load covers)
  - [ ] Minimize API calls (batch requests if possible)
  - [ ] Test with 10 concurrent users

- [ ] **Final QA**
  - [ ] Test every feature end-to-end
  - [ ] Test on 5 different devices/browsers
  - [ ] Fix all critical bugs
  - [ ] Spell-check all copy
  - [ ] Verify all links work

### Phase 4.4: Public Launch (Days 5-7)
- [ ] **Launch on Reddit**
  - [ ] Post to r/suggestmeabook: "Built a tool to find your next book based on collaborative filtering"
  - [ ] Post to r/books: "Show & Tell: Book recommendation tool I built"
  - [ ] Post to r/Goodreads: "Alternative to Goodreads recommendations"
  - [ ] Post to r/SideProject: "BookMatch - Find books you'll love"
  - [ ] Respond to ALL comments within 1 hour

- [ ] **Share on social media**
  - [ ] Twitter: Short demo video + link
  - [ ] Use hashtags: #books #reading #bookrecs #indiehackers
  - [ ] Tag book influencers (if any connections)
  - [ ] Post in relevant Discord servers (book clubs, indie makers)

- [ ] **Email launch list**
  - [ ] Subject: "BookMatch is live - find your next read"
  - [ ] Personal message thanking early supporters
  - [ ] Direct link to try it
  - [ ] Ask for feedback and shares

- [ ] **ProductHunt launch (optional)**
  - [ ] Create ProductHunt listing
  - [ ] Upload screenshots and demo
  - [ ] Post on launch day
  - [ ] Rally supporters to upvote
  - [ ] Goal: Top 10 of the day

- [ ] **Hacker News (optional)**
  - [ ] Post as "Show HN: BookMatch - Book recommendations using collaborative filtering"
  - [ ] Include technical details in post
  - [ ] Respond to technical questions
  - [ ] Be transparent about how it works

### Phase 4.5: Post-Launch Iteration (Days 7-14)
- [ ] **Collect user feedback**
  - [ ] Add feedback button in app
  - [ ] Send survey to all users after 3 days
  - [ ] Ask: What do you love? What's missing?
  - [ ] Track: Do people return? What do they click?

- [ ] **Rapid iteration**
  - [ ] Fix bugs reported within 24 hours
  - [ ] Add most-requested feature within 3 days
  - [ ] A/B test: button text, layout, copy
  - [ ] Weekly update post showing improvements

- [ ] **Growth experiments**
  - [ ] Try different Reddit communities
  - [ ] Reach out to book bloggers/influencers
  - [ ] Guest post on book sites
  - [ ] SEO: Write blog posts ("Best sci-fi books 2025")
  - [ ] Paid ads experiment (optional, $50 budget)

- [ ] **Measure success metrics**
  - [ ] Track Week 1 metrics:
    - Total users
    - Return rate (7-day)
    - Recommendations generated
    - Fulfillment clicks
    - Affiliate revenue
  - [ ] Compare to success criteria (from spec)
  - [ ] Make GO/NO-GO decision by end of Week 4

### Milestone 4 Deliverables:
- ✅ Polished, production-ready app
- ✅ Launched publicly on Reddit, Twitter, ProductHunt
- ✅ 500+ users in first week
- ✅ 50%+ return within 7 days
- ✅ Clear user feedback and testimonials
- ✅ First affiliate sale (even $5)
- ✅ Decision: Continue building or pivot

---

## Success Criteria

### Week 1-2 (MVP)
- [ ] 50+ people test prototype
- [ ] 60%+ enter books and see recommendations
- [ ] 30%+ click a recommended book
- [ ] Positive feedback from 10+ users

### Week 3 (Launch)
- [ ] 500+ unique users
- [ ] 100+ recommendations generated
- [ ] 50+ fulfillment link clicks
- [ ] 20+ Reddit upvotes/positive comments
- [ ] 5+ people share organically

### Week 4 (Validation)
- [ ] 50%+ users return within 7 days
- [ ] 100+ daily active users
- [ ] $10+ affiliate revenue
- [ ] 3+ testimonials/love messages
- [ ] Clear product-market fit signals

---

## Decision Points

### After Milestone 1:
- **GO:** 50+ email signups, APIs work, positive feedback
- **NO-GO:** <20 signups, APIs broken, no interest

### After Milestone 2:
- **GO:** 60%+ of testers get value, ask to use it again
- **NO-GO:** Recommendations are bad, people don't return

### After Milestone 3:
- **GO:** People click fulfillment links, at least 1 affiliate sale
- **NO-GO:** Nobody clicks links, no clear value from integration

### After Milestone 4:
- **DOUBLE DOWN:** Metrics hit, users love it, share it, return
- **PIVOT:** Low retention, no referrals, unclear value
- **KILL:** No traction after 4 weeks, learned lessons, move on

---

## Next Steps

**Tomorrow (Day 1):**
1. Create landing page (1 hour)
2. Test Google Books API (1 hour)
3. Share landing page on Reddit (30 min)
4. Goal: 10 email signups by end of day

**This Week (Week 1):**
- Complete Milestone 1 (Validation & Foundation)
- If validated, start Milestone 2 (Core MVP)

**Week 2:**
- Complete Milestone 2 (Core MVP)
- Start Milestone 3 (Fulfillment)

**Week 3:**
- Complete Milestone 3
- Complete Milestone 4 (Polish & Launch)

**Week 4:**
- Iterate based on feedback
- Make final GO/NO-GO decision

---

## Resources & Links

### APIs to Use
- Google Books API: https://developers.google.com/books/docs/v1/using
- Open Library API: https://openlibrary.org/developers/api
- Amazon Associates: https://affiliate-program.amazon.com/
- WorldCat (library search): https://www.worldcat.org/

### Tools
- Streamlit Docs: https://docs.streamlit.io/
- Streamlit Cloud: https://streamlit.io/cloud
- Landing Page: Carrd.co or Vercel
- Email Collection: Mailchimp (free tier)
- Analytics: Plausible or Google Analytics
- Monitoring: UptimeRobot (free)

### Launch Channels
- r/suggestmeabook
- r/books
- r/Goodreads
- r/SideProject
- ProductHunt
- Hacker News (Show HN)
- Twitter (#books #reading)
- Indie Hackers

---

**Remember:** Ship fast, get feedback, iterate. Don't overthink it.

**Success = People use it weekly and tell their friends.**
