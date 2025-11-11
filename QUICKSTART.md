# BookMatch - Quick Start Guide 🚀

**Get your app running in 2 minutes**

---

## Step 1: Run the App

```bash
cd /Users/zacharadinaev/Programm/books/app
./run.sh
```

Or directly:

```bash
cd /Users/zacharadinaev/Programm/books
streamlit run app/main.py
```

The app will open at **http://localhost:8501**

---

## Step 2: Try It Out

1. **Search for books** you love (e.g., "The Martian", "Dune", "Harry Potter")
2. **Select 3-5 books** by clicking "Add"
3. **Click "Get Recommendations"**
4. **Browse your personalized recommendations**
5. **Click "Where to Get It"** to see fulfillment options

---

## Step 3: Test the Recommender

Want to test the backend first?

```bash
python app/test_recommender.py
```

This will verify:
- ✅ Data loads correctly
- ✅ Book search works
- ✅ Recommendations generate
- ✅ Explanations appear

---

## Popular Books to Try

Use these for testing (they're in the dataset):

- **Sci-Fi**: The Martian, Dune, Ender's Game, Foundation
- **Fantasy**: Harry Potter, The Hobbit, Name of the Wind
- **Classics**: 1984, Pride and Prejudice, To Kill a Mockingbird
- **Modern**: The Hunger Games, Ready Player One, Gone Girl

---

## What to Expect

### First Run
- **Loading time**: ~15 seconds (building similarity matrix)
- **Cached after**: Instant on subsequent runs

### Features
- ✅ Search books in goodbooks-10k dataset
- ✅ Select 3-5 books you love
- ✅ Get 20 personalized recommendations
- ✅ See explanations for each recommendation
- ✅ Get links to Amazon, libraries, used book sites
- ✅ No signup required

---

## Troubleshooting

### "Module not found"
```bash
pip install -r app/requirements.txt
```

### "Data not found"
Make sure you're in the correct directory:
```bash
# Should be at: /Users/zacharadinaev/Programm/books
pwd
```

### Port already in use
```bash
streamlit run app/main.py --server.port 8502
```

### App is slow
- First load takes ~15 seconds (building similarity matrix)
- After that, it's cached and instant

---

## Next Steps

1. ✅ **Test locally** (you are here!)
2. **Share with friends** - Get feedback
3. **Deploy to Streamlit Cloud** - Make it public
4. **Launch on Reddit** - Get real users
5. **Iterate based on feedback**

---

## Need Help?

- **Documentation**: [app/README.md](app/README.md)
- **Full Roadmap**: [TODO.md](TODO.md)
- **Product Spec**: [PRODUCT_SPEC.md](PRODUCT_SPEC.md)
- **Milestone Status**: [MILESTONE_2_COMPLETE.md](MILESTONE_2_COMPLETE.md)

---

**You're ready to go! 🎉**

Open http://localhost:8501 and start discovering books!
