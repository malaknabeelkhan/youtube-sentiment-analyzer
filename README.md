# 🎬 YouTube Comment Sentiment Analyzer

An intelligent web app that uncovers the emotions hidden in YouTube comments — powered by advanced NLP.
It uses the multilingual **XLM-RoBERTa** transformer model and a clean, interactive **Streamlit** interface.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red)
![Status](https://img.shields.io/badge/Status-Active-success)


## 📸 Preview
<img width="1279" height="897" alt="Screenshot_2" src="https://github.com/user-attachments/assets/cf1de480-f0ee-4c05-8acf-7773c0dd8046" />
<img width="1279" height="901" alt="Screenshot_3" src="https://github.com/user-attachments/assets/02793087-3cb6-4fab-816c-30e474f9e4da" />
<img width="1279" height="797" alt="Screenshot_4" src="https://github.com/user-attachments/assets/b10b87ab-443f-401c-bfa5-6421e6af184e" />
<img width="1264" height="799" alt="Screenshot_5" src="https://github.com/user-attachments/assets/2991d994-dbf4-492e-91dc-510d48d0116b" />
<img width="1279" height="972" alt="Screenshot_10" src="https://github.com/user-attachments/assets/36b25fb8-f3fa-47eb-a946-06fbd40ed825" />
<img width="1276" height="771" alt="Screenshot_7" src="https://github.com/user-attachments/assets/37db9c05-7384-4bbd-8ba0-84e8602af532" />




## 🎯 What This App Does

Have you ever wanted to know what people *really* think about a YouTube video?
This app instantly analyzes thousands of comments and reveals whether viewers are positive, negative, or neutral.

Whether you’re:

* A **content creator** tracking audience reactions
* A **marketer** measuring campaign impact
* Or just curious about community opinions

...this tool turns comment data into clear insights — all from a single video link.


## ✨ Features

* ⚡ **Bulk Analysis** – Analyze up to **10,000 comments** at once
* 🌍 **Multilingual AI** – Powered by **XLM-RoBERTa**, detects sentiment in 100+ languages
* 📈 **Live Feedback** – Watch progress as comments are fetched and analyzed
* 🧭 **Visual Dashboard** – See sentiment breakdowns via pie charts and summaries
* 🔍 **Filtering & Sorting** – Organize by sentiment, likes, or time
* 💾 **Export Results** – Download detailed results as CSV or Excel files
* 🎯 **Confidence Scores** – Know how certain the model is about each prediction


## 🚀 Getting Started

### Requirements

* Python 3.8 or later
* A [YouTube Data API key](https://console.cloud.google.com/)
* At least 8GB RAM (16GB recommended)
* GPU optional but speeds things up dramatically

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/yourusername/youtube-sentiment-analyzer.git
   cd youtube-sentiment-analyzer
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Add your API key**

   Create a `.env.txt` file in the project folder:

   ```
   API_KEY=your_youtube_api_key_here
   ```

4. **Download the sentiment model (run once)**

   ```python
   from transformers import AutoTokenizer, AutoModelForSequenceClassification

   model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
   tokenizer = AutoTokenizer.from_pretrained(model_name)
   model = AutoModelForSequenceClassification.from_pretrained(model_name)

   tokenizer.save_pretrained("./saved_xlm_model")
   model.save_pretrained("./saved_xlm_model")
   ```

5. **Start the app**

   ```bash
   streamlit run app.py
   ```

Then open your browser at **[http://localhost:8501](http://localhost:8501)** 🎉


## 🧭 How to Use

1. Paste any YouTube video link into the input box.
2. Choose how many comments to analyze (from 10 to 10,000).
3. Click **“Analyze”** and let the AI do the work.
4. Explore results with charts, filters, and downloadable CSV reports.


## 🏗️ Project Structure

<img width="502" height="280" alt="c" src="https://github.com/user-attachments/assets/0d57f642-8832-4444-bf1d-0c4eaf5c3586" />




## ⚙️ Under the Hood

### Architecture

* **main.py** handles all data fetching, preprocessing, and prediction logic.
* **app.py** is the Streamlit front end — simple, fast, and interactive.

### The Model

This app uses **XLM-RoBERTa**, a transformer fine-tuned for multilingual sentiment analysis:

* Understands context and tone, not just keywords
* Works across 100+ languages
* Provides confidence levels
* Handles sarcasm and mixed emotions surprisingly well



## ⚡ Performance

| Metric       | Typical Value                             |
| ------------ | ----------------------------------------- |
| **Speed**    | ~30 seconds for 1,000 comments (with GPU) |
| **Accuracy** | 85–92% across various datasets            |
| **Scale**    | Tested up to 10,000 comments per run      |



## 📊 What You Get

* Overall sentiment breakdown (Positive / Neutral / Negative)
* Visual pie chart summary
* Detailed table with:

  * Comment text
  * Sentiment label
  * Confidence score
  * Author and timestamp
* Downloadable CSV for further analysis


## 🧩 Troubleshooting

**❌ “Invalid YouTube URL”**

* Make sure it’s the full link, e.g. `https://www.youtube.com/watch?v=...`

**❌ “Failed to load model”**

* Re-run the download script above and check the `saved_xlm_model/` folder.

**⚠️ “API quota exceeded”**

* The YouTube API has a daily quota (10,000 units).
* Each 100 comments ≈ 1 unit. Wait 24h or request a quota increase.

**🐢 Slow performance?**

* Lower batch size or comment count.
* Use Colab/RunPod for free GPU runtime.
* Close extra programs to free memory.


## 🔮 Future Plans

* [ ] Emotion detection (joy, anger, sadness, etc.)
* [ ] Spam/bot filtering
* [ ] Compare multiple videos side-by-side
* [ ] Database for historical analysis
* [ ] Real-time monitoring with alerts
* [ ] Topic clustering to reveal trends
* [ ] Docker support for easier deployment

## 🤝 Contributing

Got ideas or found bugs? Contributions are always welcome!

1. Fork this repo
2. Create a new branch: `git checkout -b feature-name`
3. Make your changes and test them
4. Submit a pull request 🚀

For big changes, open an issue first to discuss it.


## 📝 License

Licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.

## 🙏 Credits

Huge thanks to:

* **Hugging Face** for the Transformers library
* **Streamlit** for simplifying web app building
* **YouTube Data API** for providing comment access
* The amazing **NLP research community**


## 📬 Contact

**Malak Nabeel Khan**
📧 Email: [malaknabeelkhan12@gmail.com](mailto:malaknabeelkhan12@gmail.com)
📍 Location: Peshawar, Pakistan
🔗 LinkedIn: *https://www.linkedin.com/in/malaknabeelkhan/*


⭐ **If you like this project, give it a star!**
Your support helps others discover it and keeps the project growing.


*Built with ❤️ using Python, Transformers, and Streamlit.*

