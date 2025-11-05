import re
import html
from dotenv import load_dotenv
import os
import pandas as pd
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import math
from typing import Optional, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YouTubeSentimentAnalyzer:
    # A class to fetch YouTube comments and perform sentiment analysis.
    
    def __init__(self, model_dir: str = "./saved_xlm_model"):
    
        
        # model_dir: Path to the saved model directory
        self.model_dir = model_dir
        self.api_key = self._load_api()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.labels = ["Negative", "Neutral", "Positive"]
        
        # Load model and tokenizer
        self._load_model()
        
        logger.info(f"Model loaded on device: {self.device}")
    
    def _load_api(self) -> str:
        # Load API key from environment file
        dotenv_path = r"D:\Projects\03_YoutubeCommentsSentimentAnalysis\.env.txt"
        
        # Try multiple locations
        if os.path.exists(dotenv_path):
            load_dotenv(dotenv_path)
        else:
            load_dotenv()  # Load from default .env file
        
        api_key = os.getenv("API_KEY")
        if not api_key:
            raise ValueError("API_KEY not found in environment variables")
        
        return api_key
    
    def _load_model(self):
        #Load the sentiment analysis model and tokenizer
        if not os.path.exists(self.model_dir):
            raise FileNotFoundError(
                f"The directory '{self.model_dir}' does not exist. "
                "Please make sure your XLM model is saved there."
            )
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()
    
    @staticmethod
    def extract_video_id(url: str) -> Optional[str]:
        # Take youtube url and return video id or none if invalid
        patterns = [
            r"(?:v=|/)([a-zA-Z0-9_-]{11}).*",
            r"(?:youtu\.be/)([a-zA-Z0-9_-]{11})",
            r"(?:embed/)([a-zA-Z0-9_-]{11})",
            r"(?:watch\?v=)([a-zA-Z0-9_-]{11})"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        
        return None
    
    @staticmethod
    def preprocess_text(text: str) -> str:
        
        if pd.isna(text):
            return ""
        
        # Unescape HTML entities
        text = html.unescape(str(text))
        
        # Remove URLs
        text = re.sub(r"http\S+|www\.\S+", "", text)
        
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()
        
        return text
    
    def fetch_comments(
        self, 
        url: str, 
        max_comments: int = 100,
        progress_callback=None
    ) -> pd.DataFrame:
        """
        Fetch comments from a YouTube video.
        
        Args:
            url: YouTube video URL
            max_comments: Maximum number of comments to fetch
            progress_callback: Optional callback function for progress updates
            
        Returns:
            DataFrame with comments
        """
        video_id = self.extract_video_id(url)
        if not video_id:
            raise ValueError("Invalid YouTube URL")
        
        try:
            youtube = build("youtube", "v3", developerKey=self.api_key)
            comments = []
            fetched = 0
            next_page_token = None
            
            while fetched < max_comments:
                request = youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    textFormat="plainText",
                    maxResults=min(100, max_comments - fetched),
                    pageToken=next_page_token
                )
                
                response = request.execute()
                
                for item in response.get("items", []):
                    snippet = item["snippet"]["topLevelComment"]["snippet"]
                    comments.append({
                        "Comment": snippet["textDisplay"],
                        "Author": snippet["authorDisplayName"],
                        "Likes": snippet["likeCount"],
                        "TimeStamp": snippet["publishedAt"]
                    })
                    fetched += 1
                    
                    if progress_callback:
                        progress_callback(fetched, max_comments)
                    
                    if fetched >= max_comments:
                        break
                
                next_page_token = response.get("nextPageToken")
                if not next_page_token:
                    break
            
            logger.info(f"Fetched {fetched} comments")
            return pd.DataFrame(comments)
        
        except HttpError as e:
            logger.error(f"YouTube API error: {e}")
            raise Exception(f"Failed to fetch comments: {str(e)}")
    
    def predict_sentiments(
        self,
        df: pd.DataFrame,
        batch_size: int = 32,
        progress_callback=None
    ) -> pd.DataFrame:
        """
        Predict sentiments for comments in DataFrame.
        
        Args:
            df: DataFrame with 'Comment' column
            batch_size: Batch size for inference
            progress_callback: Optional callback for progress updates
            
        Returns:
            DataFrame with sentiment predictions
        """
        if "Comment" not in df.columns:
            raise ValueError("DataFrame must contain a 'Comment' column")
        
        # Preprocess comments
        df["Comment"] = df["Comment"].apply(self.preprocess_text)
        
        all_labels = []
        all_confidences = []
        
        n = len(df)
        num_batches = math.ceil(n / batch_size)
        
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, n)
            batch_texts = df["Comment"][start_idx:end_idx].tolist()
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128
            ).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = F.softmax(outputs.logits, dim=-1)
                preds = torch.argmax(probs, dim=1)
            
            all_labels.extend([self.labels[p] for p in preds.cpu().numpy()])
            all_confidences.extend(probs.max(dim=1).values.cpu().numpy())
            
            if progress_callback:
                progress_callback(i + 1, num_batches)
        
        df["Sentiment"] = all_labels
        df["Confidence"] = [round(conf, 4) for conf in all_confidences]
        
        return df
    
    def analyze_video(
        self,
        url: str,
        max_comments: int = 100,
        batch_size: int = 32,
        fetch_progress_callback=None,
        sentiment_progress_callback=None
    ) -> Tuple[pd.DataFrame, dict]:
        """
        Complete analysis pipeline: fetch comments and predict sentiments.
        
        Args:
            url: YouTube video URL
            max_comments: Maximum comments to fetch
            batch_size: Batch size for sentiment analysis
            fetch_progress_callback: Progress callback for fetching
            sentiment_progress_callback: Progress callback for sentiment analysis
            
        Returns:
            Tuple of (DataFrame with results, summary statistics dict)
        """
        # Fetch comments
        df = self.fetch_comments(url, max_comments, fetch_progress_callback)
        
        if len(df) == 0:
            raise ValueError("No comments found for this video")
        
        # Predict sentiments
        df = self.predict_sentiments(df, batch_size, sentiment_progress_callback)
        
        # Calculate summary statistics
        summary = {
            "total_comments": len(df),
            "positive": (df["Sentiment"] == "Positive").sum(),
            "neutral": (df["Sentiment"] == "Neutral").sum(),
            "negative": (df["Sentiment"] == "Negative").sum(),
            "avg_confidence": df["Confidence"].mean(),
            "positive_pct": (df["Sentiment"] == "Positive").sum() / len(df) * 100,
            "neutral_pct": (df["Sentiment"] == "Neutral").sum() / len(df) * 100,
            "negative_pct": (df["Sentiment"] == "Negative").sum() / len(df) * 100,
        }
        
        return df, summary
    
    @staticmethod
    def save_to_csv(df: pd.DataFrame, filename: str = "youtube_sentiment_results.csv") -> str:
        """
        Save results to CSV file.
        
        Args:
            df: DataFrame to save
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        df.to_csv(filename, index=False, encoding="utf-8")
        logger.info(f"Results saved to {filename}")
        return filename


# Example usage
if __name__ == "__main__":
    analyzer = YouTubeSentimentAnalyzer()
    
    url = "https://youtu.be/cAfXofhx0SM?si=UBKpxekh8stHI09D"
    
    try:
        df, summary = analyzer.analyze_video(url, max_comments=100)
        
        print("\n=== Sentiment Analysis Summary ===")
        print(f"Total Comments: {summary['total_comments']}")
        print(f"Positive: {summary['positive']} ({summary['positive_pct']:.1f}%)")
        print(f"Neutral: {summary['neutral']} ({summary['neutral_pct']:.1f}%)")
        print(f"Negative: {summary['negative']} ({summary['negative_pct']:.1f}%)")
        print(f"Average Confidence: {summary['avg_confidence']:.4f}")
        
        print("\n=== Sample Results ===")
        print(df.head())
        
        analyzer.save_to_csv(df)
        
    except Exception as e:
        logger.error(f"Error: {e}")
