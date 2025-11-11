# BookMatch - Streamlit MVP

Discover books you'll love. Find them anywhere.

## Quick Start

### Run Locally

```bash
# From the books/ directory
cd app/
streamlit run main.py
```

The app will open at http://localhost:8501

### Test the Recommender

```bash
python app/test_recommender.py
```

## Project Structure

```
app/
├── main.py                # Streamlit app (main entry point)
├── recommender.py         # ML recommendation engine
├── book_api.py           # External book API client (Open Library)
├── book_mapper.py        # Map external books to internal dataset
├── test_recommender.py   # Test script
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## How It Works

1. **User Input**: User searches and selects 3-5 books they love
2. **Book Mapping**: Maps external books to goodbooks-10k dataset using fuzzy matching
3. **Recommendation**: Uses item-based collaborative filtering to find similar books
4. **Fulfillment**: Shows links to Amazon, libraries, used book sites, etc.

## Features

### MVP (Current)
- ✅ Book search (searches goodbooks-10k dataset)
- ✅ Select 3-5 books
- ✅ Get 20 personalized recommendations
- ✅ Explanations for each recommendation
- ✅ Fulfillment links (Amazon, WorldCat, ThriftBooks, etc.)
- ✅ Session-based (no accounts needed)

### Coming Soon
- Add external book search (Open Library API)
- User accounts (optional)
- Save recommendations to list
- Better explanations
- More fulfillment options

## Deployment

### Streamlit Cloud (Free)

1. **Create GitHub repo:**
   ```bash
   cd /path/to/books
   git add app/
   git commit -m "Add BookMatch app"
   git push origin main
   ```

2. **Deploy to Streamlit Cloud:**
   - Go to https://streamlit.io/cloud
   - Click "New app"
   - Select your repo
   - Set main file path: `app/main.py`
   - Deploy!

3. **Important**: Make sure `data_goodbooks_10k/` is in the repo (or uploaded separately)

### Environment Variables

No API keys needed for MVP! Open Library API doesn't require authentication.

Optional for future:
- `AMAZON_AFFILIATE_TAG`: Your Amazon affiliate ID

## Performance

- **Data loading**: ~5 seconds (cached after first load)
- **Similarity matrix**: ~10 seconds to build (cached)
- **Recommendation generation**: <3 seconds
- **Memory usage**: ~1-2GB (similarity matrix is large)

## Tech Stack

- **Frontend**: Streamlit (Python)
- **Backend**: Built into Streamlit
- **ML**: Scikit-learn (cosine similarity, SVD)
- **Data**: goodbooks-10k (10,000 books, 6M ratings)
- **APIs**: Open Library (book search)

## Troubleshooting

### "Module not found" errors
```bash
pip install -r requirements.txt
```

### "Data not found" errors
Make sure you're running from the correct directory:
```bash
cd /path/to/books
streamlit run app/main.py
```

### Slow performance
The first load builds the similarity matrix (takes ~10 seconds). After that, it's cached.

### No recommendations
Make sure you select books that exist in the goodbooks-10k dataset. Try popular books like:
- The Martian
- Dune
- Harry Potter
- The Hunger Games

## Next Steps

1. **Test locally**: Run `streamlit run app/main.py`
2. **Test recommender**: Run `python app/test_recommender.py`
3. **Deploy to Streamlit Cloud**: Follow deployment instructions above
4. **Share with friends**: Get feedback!
5. **Iterate**: Add features based on feedback

## Known Issues

- Book search only searches internal dataset (goodbooks-10k)
- No external API integration yet (planned for Phase 2)
- Similarity matrix takes time to build on first load
- Some books may not have cover images

## Contact

Built for BookMatch MVP - Week 1-2
