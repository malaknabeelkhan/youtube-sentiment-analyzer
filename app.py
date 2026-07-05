import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import sys
from main import YouTubeSentimentAnalyzer
from csv_import import prepare_comments_dataframe, summarize_sentiments

# Page configuration
st.set_page_config(
    page_title="YouTube Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #FF0000, #282828);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #FF0000;
    }
    .stDownloadButton button {
        background-color: #FF0000;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analyzer' not in st.session_state:
    st.session_state.analyzer = None
if 'results_df' not in st.session_state:
    st.session_state.results_df = None
if 'summary' not in st.session_state:
    st.session_state.summary = None
if 'analyzed' not in st.session_state:
    st.session_state.analyzed = False


@st.cache_resource
def load_analyzer():
    """Load the sentiment analyzer (cached)."""
    try:
        analyzer = YouTubeSentimentAnalyzer()
        return analyzer, None
    except Exception as e:
        return None, str(e)


def create_sentiment_pie_chart(summary):
    """Create a pie chart for sentiment distribution."""
    labels = ['Positive', 'Neutral', 'Negative']
    values = [summary['positive'], summary['neutral'], summary['negative']]
    colors = ['#00D26A', '#FFA500', '#FF4444']
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        marker=dict(colors=colors),
        textinfo='label+percent',
        textfont_size=14,
        hole=0.4
    )])
    
    fig.update_layout(
        title="Sentiment Distribution",
        height=400,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    
    return fig


def create_sentiment_bar_chart(summary):
    """Create a bar chart for sentiment counts."""
    sentiments = ['Positive', 'Neutral', 'Negative']
    counts = [summary['positive'], summary['neutral'], summary['negative']]
    colors = ['#00D26A', '#FFA500', '#FF4444']
    
    fig = go.Figure(data=[go.Bar(
        x=sentiments,
        y=counts,
        marker_color=colors,
        text=counts,
        textposition='auto',
    )])
    
    fig.update_layout(
        title="Sentiment Counts",
        xaxis_title="Sentiment",
        yaxis_title="Number of Comments",
        height=400
    )
    
    return fig


def create_confidence_histogram(df):
    """Create a histogram for confidence scores."""
    fig = px.histogram(
        df,
        x='Confidence',
        nbins=30,
        title='Confidence Score Distribution',
        color_discrete_sequence=['#FF0000']
    )
    
    fig.update_layout(
        xaxis_title="Confidence Score",
        yaxis_title="Frequency",
        height=400
    )
    
    return fig


def create_timeline_chart(df):
    """Create a timeline chart showing sentiment over time."""
    df_copy = df.copy()
    df_copy['TimeStamp'] = pd.to_datetime(df_copy['TimeStamp'])
    df_copy = df_copy.sort_values('TimeStamp')
    
    # Group by date and sentiment
    df_copy['Date'] = df_copy['TimeStamp'].dt.date
    sentiment_timeline = df_copy.groupby(['Date', 'Sentiment']).size().reset_index(name='Count')
    
    fig = px.line(
        sentiment_timeline,
        x='Date',
        y='Count',
        color='Sentiment',
        title='Sentiment Timeline',
        color_discrete_map={'Positive': '#00D26A', 'Neutral': '#FFA500', 'Negative': '#FF4444'}
    )
    
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Number of Comments",
        height=400
    )
    
    return fig


def main():
    # Header
    st.markdown('<h1 class="main-header">🎬 YouTube Comment Sentiment Analyzer</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/b/b8/YouTube_Logo_2017.svg", width=200)
        st.header("⚙️ Settings")
        
        # Load analyzer
        with st.spinner("Loading model..."):
            analyzer, error = load_analyzer()
        
        if error:
            st.error(f"❌ Failed to load model: {error}")
            st.info("Please ensure the model directory './saved_xlm_model' exists and contains the trained model.")
            st.stop()
        else:
            st.success("✅ Model loaded successfully!")
        
        st.markdown("---")
        
        # Input fields
        input_source = st.radio(
            "📥 Input Source",
            options=["YouTube URL", "CSV Upload"],
            help="Use a live video URL or an exported comments CSV."
        )

        url = None
        csv_file = None
        if input_source == "YouTube URL":
            url = st.text_input(
                "📎 YouTube Video URL",
                placeholder="https://www.youtube.com/watch?v=...",
                help="Enter the full YouTube video URL"
            )
        else:
            csv_file = st.file_uploader(
                "📄 Comments CSV",
                type=["csv"],
                help="Supports CSV exports from Xquik and other tools with Comment, text, tweet, body, message, or content columns."
            )
        
        max_comments = st.slider(
            "📊 Number of Comments",
            min_value=10,
            max_value=10000,
            value=100,
            step=10,
            help="Maximum number of comments to analyze (up to 10,000)"
        )
        
        batch_size = st.select_slider(
            "🔢 Batch Size",
            options=[16, 32, 64, 128],
            value=32,
            help="Larger batch sizes are faster but require more memory"
        )
        
        st.markdown("---")
        
        analyze_button = st.button("🚀 Analyze Comments", use_container_width=True, type="primary")
        
        if st.session_state.analyzed:
            if st.button("🔄 Reset", use_container_width=True):
                st.session_state.results_df = None
                st.session_state.summary = None
                st.session_state.analyzed = False
                st.rerun()
    
    # Main content area
    if analyze_button:
        st.session_state.analyzed = False
        
        if input_source == "YouTube URL":
            if not url:
                st.error("❌ Please enter a YouTube video link.")
                return

            # Validate URL
            video_id = YouTubeSentimentAnalyzer.extract_video_id(url)
            if not video_id:
                st.error("❌ Invalid YouTube URL. Please enter a valid YouTube video link.")
                return
        elif csv_file is None:
            st.error("❌ Please upload a CSV file.")
            return

        try:
            if input_source == "YouTube URL":
                # Progress tracking
                st.info(f"📥 Fetching up to {max_comments} comments from YouTube...")
                fetch_progress = st.progress(0)
                fetch_status = st.empty()

                def fetch_callback(current, total):
                    progress = min(current / total, 1.0)
                    fetch_progress.progress(progress)
                    fetch_status.text(f"Fetched {current}/{total} comments")

                # Fetch comments
                df = analyzer.fetch_comments(url, max_comments, fetch_callback)
                fetch_progress.empty()
                fetch_status.empty()

                st.success(f"✅ Fetched {len(df)} comments!")
            else:
                df = prepare_comments_dataframe(pd.read_csv(csv_file), source="CSV upload")
                st.success(f"✅ Loaded {len(df)} comments from CSV!")

            # Sentiment analysis
            st.info("🔍 Analyzing sentiments...")
            sentiment_progress = st.progress(0)
            sentiment_status = st.empty()
            
            def sentiment_callback(current, total):
                progress = current / total
                sentiment_progress.progress(progress)
                sentiment_status.text(f"Processing batch {current}/{total}")
            
            # Analyze sentiments
            df = analyzer.predict_sentiments(df, batch_size, sentiment_callback)
            sentiment_progress.empty()
            sentiment_status.empty()
            
            # Calculate summary
            summary = summarize_sentiments(df)
            
            # Store in session state
            st.session_state.results_df = df
            st.session_state.summary = summary
            st.session_state.analyzed = True
            
            st.success("✅ Analysis complete!")
            st.balloons()
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            return
    
    # Display results
    if st.session_state.analyzed and st.session_state.results_df is not None:
        df = st.session_state.results_df
        summary = st.session_state.summary
        
        st.markdown("---")
        st.header("📊 Analysis Results")
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Comments", summary['total_comments'])
        with col2:
            st.metric("Positive", f"{summary['positive']} ({summary['positive_pct']:.1f}%)")
        with col3:
            st.metric("Neutral", f"{summary['neutral']} ({summary['neutral_pct']:.1f}%)")
        with col4:
            st.metric("Negative", f"{summary['negative']} ({summary['negative_pct']:.1f}%)")
        
        st.markdown("---")
        
        # Visualizations
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Distribution", "📊 Details", "🎯 Confidence", "⏱️ Timeline"])
        
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(create_sentiment_pie_chart(summary), use_container_width=True)
            with col2:
                st.plotly_chart(create_sentiment_bar_chart(summary), use_container_width=True)
            
            st.metric("Average Confidence Score", f"{summary['avg_confidence']:.4f}")
        
        with tab2:
            st.subheader("📝 Comment Details")
            
            # Filter options
            col1, col2 = st.columns([1, 3])
            with col1:
                sentiment_filter = st.multiselect(
                    "Filter by Sentiment",
                    options=["Positive", "Neutral", "Negative"],
                    default=["Positive", "Neutral", "Negative"]
                )
            
            with col2:
                sort_by = st.selectbox(
                    "Sort by",
                    options=["TimeStamp", "Likes", "Confidence"],
                    index=0
                )
            
            # Filter and display
            filtered_df = df[df["Sentiment"].isin(sentiment_filter)].copy()
            filtered_df = filtered_df.sort_values(by=sort_by, ascending=False)
            
            # Add color coding
            def highlight_sentiment(row):
                colors = {
                    'Positive': 'background-color: #d4edda',
                    'Neutral': 'background-color: #fff3cd',
                    'Negative': 'background-color: #f8d7da'
                }
                return [colors.get(row['Sentiment'], '')] * len(row)
            
            st.dataframe(
                filtered_df.style.apply(highlight_sentiment, axis=1),
                use_container_width=True,
                height=500
            )
        
        with tab3:
            st.plotly_chart(create_confidence_histogram(df), use_container_width=True)
            
            # Show low confidence comments
            st.subheader("⚠️ Low Confidence Predictions")
            low_conf_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
            low_conf_df = df[df["Confidence"] < low_conf_threshold].sort_values("Confidence")
            
            if len(low_conf_df) > 0:
                st.write(f"Found {len(low_conf_df)} comments with confidence below {low_conf_threshold}")
                st.dataframe(low_conf_df[["Comment", "Sentiment", "Confidence"]], use_container_width=True)
            else:
                st.success(f"No comments found with confidence below {low_conf_threshold}")
        
        with tab4:
            try:
                st.plotly_chart(create_timeline_chart(df), use_container_width=True)
                
                # Show recent comments
                st.subheader("🕒 Most Recent Comments")
                df_sorted = df.sort_values("TimeStamp", ascending=False)
                st.dataframe(
                    df_sorted[["TimeStamp", "Comment", "Sentiment", "Author"]].head(10),
                    use_container_width=True
                )
            except Exception as e:
                st.warning("Unable to create timeline chart. This may be due to insufficient data.")
        
        # Download section
        st.markdown("---")
        st.header("💾 Download Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # CSV download
            csv = df.to_csv(index=False, encoding='utf-8')
            st.download_button(
                label="📥 Download as CSV",
                data=csv,
                file_name=f"youtube_sentiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col2:
            # Excel download
            import io
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Comments', index=False)
                
                # Add summary sheet
                summary_df = pd.DataFrame([summary])
                summary_df.to_excel(writer, sheet_name='Summary', index=False)
            
            st.download_button(
                label="📥 Download as Excel",
                data=buffer.getvalue(),
                file_name=f"youtube_sentiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
    
    elif not st.session_state.analyzed:
        # Welcome message
        st.info("👆 Enter a YouTube video URL in the sidebar and click 'Analyze Comments' to get started!")
        
        st.markdown("""
        ### 🎯 Features:
        - 📊 Analyze up to 10,000 YouTube comments
        - 🤖 AI-powered sentiment analysis (Positive, Neutral, Negative)
        - 📈 Interactive visualizations and charts
        - 📉 Confidence score analysis
        - ⏱️ Timeline view of sentiment trends
        - 💾 Export results to CSV or Excel
        
        ### 📝 How to use:
        1. Paste a YouTube video URL in the sidebar
        2. Select the number of comments to analyze (10-10,000)
        3. Click "Analyze Comments" button
        4. View results and download the analysis!
        """)


if __name__ == "__main__":
    main()
