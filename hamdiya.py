"""
=============================================================================
 مسلسل حمديه - Text Mining & Sentiment Analysis
 Course: Big Data & Data Science
 University of Baghdad
 Tools: Python, Scikit-learn, Gensim, PyArabic, Pandas, Matplotlib
=============================================================================
"""

import re
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import warnings
warnings.filterwarnings('ignore')

# Arabic text shaping for matplotlib (optional)
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    ARABIC_SHAPING = True
except Exception:
    ARABIC_SHAPING = False

_ARABIC_RE = re.compile(r'[\u0600-\u06FF]')

def shape_arabic_if_needed(text: str) -> str:
    if not text:
        return text
    if ARABIC_SHAPING and _ARABIC_RE.search(text):
        return get_display(arabic_reshaper.reshape(text))
    return text

if not ARABIC_SHAPING:
    print("[INFO] Arabic shaping libs not installed — labels may appear reversed. "
          "Install: pip install arabic-reshaper python-bidi")


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────
def load_comments(filepath: str) -> list[str]:
    """Load raw comments from text file exported via CommentExporter extension."""
    with open(filepath, 'r', encoding='utf-8') as f:
        raw = f.read()
    lines = [l.strip().strip('"') for l in raw.strip().split('\n')]
    comments = [l for l in lines if l and len(l) > 3]
    print(f"[✓] Loaded {len(comments)} comments from: {filepath}")
    return comments


# ─────────────────────────────────────────────
# 2. PREPROCESSING PIPELINE
# ─────────────────────────────────────────────

# Arabic stopwords (MSA + Iraqi dialect)
ARABIC_STOPWORDS = set([
    'في','من','على','إلى','عن','مع','هذا','هذه','هو','هي','هم','أن','إن',
    'كان','كانت','لا','ما','لم','لن','قد','التي','الذي','الذين','كل','بعض',
    'حتى','كما','أو','أم','بل','لكن','ثم','و','ف','ب','ل','يا','اي',
    'ان','لي','انا','عليك','يكون','كانو','هناك','لها','وان','يكن','ومن',
    'فيه','كله','هيچ','هاي','هلا','هله','مو','شون','بيها','بيه','عليه',
    'اله','ورا','واحد','واحده','وحده','وحد','هذي','ذاك','هلق','شلون',
    'شنو','شو','بس','لو','اللي','تنعاد','شوكت','وهو','وهي','وهم',
    'اشوف','يشوف','وراه','الج','الك','الها','الهم','ليش','وش','علينا',
])

def normalize_arabic(text: str) -> str:
    """Full Arabic text normalization pipeline."""
    # Remove URLs and mentions
    text = re.sub(r'http\S+|@\S+', '', text)
    # Remove diacritics (تشكيل)
    text = re.sub(r'[\u064B-\u065F\u0610-\u061A\u06D6-\u06DC]', '', text)
    # Normalize Alef variants → ا
    text = re.sub(r'[أإآٱ]', 'ا', text)
    # Normalize Teh Marbuta → ه
    text = re.sub(r'ة', 'ه', text)
    # Normalize Waw variants
    text = re.sub(r'ؤ', 'و', text)
    # Normalize Yeh variants
    text = re.sub(r'[ئى]', 'ي', text)
    # Remove non-Arabic characters (keep spaces)
    text = re.sub(r'[^\u0600-\u06FF\s]', ' ', text)
    # Remove character elongation (تطويل) e.g. رووووعه → روعه
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize Arabic text, optionally removing stopwords."""
    tokens = text.split()
    tokens = [t for t in tokens if len(t) > 2]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ARABIC_STOPWORDS]
    return tokens

def preprocess_pipeline(comments: list[str]) -> tuple[list[str], list[list[str]]]:
    """Apply full preprocessing pipeline to all comments."""
    normalized = [normalize_arabic(c) for c in comments]
    tokenized = [tokenize(c) for c in normalized]
    print(f"[✓] Preprocessing complete. Avg tokens/comment: "
          f"{np.mean([len(t) for t in tokenized]):.1f}")
    return normalized, tokenized


# ─────────────────────────────────────────────
# 3. SENTIMENT ANALYSIS
# ─────────────────────────────────────────────

# Lexicon-based sentiment (Iraqi Arabic + MSA)
POSITIVE_LEXICON = set([
    'ابدع','ابداع','مبدع','مبدعه','روعه','روعه','رائع','رائعه','جميل','جميله',
    'ممتاز','ممتازه','احسن','احلى','حلو','حلوه','نجاح','ناجح','ناجحه','تميز',
    'متميز','راقي','راقيه','فنان','فنانه','بارع','بارعه','قوي','قويه',
    'احترام','تقدير','حب','محبوب','جداره','ابدعت','تستحق','توفيق','اجادت',
    'اتقنت','شكرا','تحيه','عاشت','نجمه','نجم','بطله','بطل','مميز','مميزه',
    'اروع','احلة','كلش','تفوقت','صامده','حنون','حنونه','مهذب','طبيعي',
    'ياعيني','ورده','سعيده','فرح','يفرح','سعادة','هايل','هايله','تكريم',
    'يستاهل','يستاهلين','محبوبه','نتمنى','موفق','موفقه','حفظ','بكل','جداره',
    'خير','رقي','ادت','تجنن','يجنن','كووول','رفيعه','متمكنه','احبها',
])

NEGATIVE_LEXICON = set([
    'سيئ','سيئه','رديء','فاشل','فاشله','ضعيف','ضعيفه','هفوات','اخطاء',
    'خطا','بطيء','ملل','مملة','انتقاد','مشكله','مشكلة','ازعج','ضايق',
    'قهر','حزن','حزين','موت','مات','وفاة','استشهد','شهيد','صراخ','بكيت',
    'بكاء','ظلم','خسر','فقد','فقدان','خوف','يخاف','مصيبه','كذب',
    'غضب','معصبه','مكسوف','هفوة','خطأ','يغلط','غلطة','فشل','اساء',
    'سلبي','مزعج','خذلان','فشل','تغيرت','فقر','فقيره','عصبيته','طعس',
])

def lexicon_sentiment(tokens: list[str]) -> dict:
    """Score comment sentiment using Arabic lexicon."""
    pos = sum(1 for t in tokens if t in POSITIVE_LEXICON)
    neg = sum(1 for t in tokens if t in NEGATIVE_LEXICON)
    score = pos - neg
    if score > 0:
        label = 'positive'
    elif score < 0:
        label = 'negative'
    else:
        label = 'neutral'
    return {'label': label, 'pos_count': pos, 'neg_count': neg, 'score': score}

def run_sentiment_analysis(tokenized: list[list[str]]) -> pd.DataFrame:
    """Apply sentiment analysis to all comments."""
    results = [lexicon_sentiment(tokens) for tokens in tokenized]
    df = pd.DataFrame(results)
    dist = df['label'].value_counts()
    pct = df['label'].value_counts(normalize=True) * 100
    print(f"\n[✓] Sentiment Analysis Results:")
    print(f"    Positive: {dist.get('positive', 0)} ({pct.get('positive', 0):.1f}%)")
    print(f"    Neutral:  {dist.get('neutral',  0)} ({pct.get('neutral',  0):.1f}%)")
    print(f"    Negative: {dist.get('negative', 0)} ({pct.get('negative', 0):.1f}%)")
    return df


# ─────────────────────────────────────────────
# 4. TOPIC MODELING (LDA)
# ─────────────────────────────────────────────

# Human-readable topic labels (post-hoc interpretation)
TOPIC_LABELS = {
    0: "Acting Performance",
    1: "Series Continuation",
    2: "Story & Ending",
    3: "Character Analysis",
    4: "General Appreciation",
}

def run_lda_topic_modeling(
    tokenized: list[list[str]],
    n_topics: int = 5,
    n_top_words: int = 10
) -> tuple:
    """
    Run LDA topic modeling on tokenized comments.
    Returns: (lda_model, vectorizer, doc_topic_matrix, topics_dict)
    """
    docs = [' '.join(tokens) for tokens in tokenized if len(tokens) >= 2]

    vectorizer = CountVectorizer(max_df=0.90, min_df=2, max_features=500)
    dtm = vectorizer.fit_transform(docs)
    feature_names = vectorizer.get_feature_names_out()

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method='batch',
        max_iter=100,
        random_state=42,
        doc_topic_prior=0.1,
        topic_word_prior=0.01
    )
    doc_topic = lda.fit_transform(dtm)

    topics = {}
    print(f"\n[✓] LDA Topic Modeling ({n_topics} topics):")
    for i, topic in enumerate(lda.components_):
        top_idx = topic.argsort()[-n_top_words:][::-1]
        top_terms = [feature_names[j] for j in top_idx]
        label = TOPIC_LABELS.get(i, f"Topic {i+1}")
        topics[i] = {'label': label, 'terms': top_terms, 'weight': topic[top_idx].tolist()}
        print(f"    Topic {i+1} [{label}]: {', '.join(top_terms[:6])}")

    return lda, vectorizer, doc_topic, topics


# ─────────────────────────────────────────────
# 5. TEMPORAL EVOLUTION ANALYSIS
# ─────────────────────────────────────────────

def simulate_temporal_evolution(comments: list[str], sent_df: pd.DataFrame) -> pd.DataFrame:
    """
    Since CommentExporter exports without timestamps, we approximate temporal
    evolution by treating comment order as a proxy for time (comments are
    typically in reverse-chronological order on Facebook).
    """
    n = len(comments)
    segment_size = n // 5
    segments = []
    for i in range(5):
        start = i * segment_size
        end = start + segment_size if i < 4 else n
        chunk = sent_df.iloc[start:end]
        total = len(chunk)
        pct_pos = (chunk['label'] == 'positive').sum() / total * 100
        pct_neg = (chunk['label'] == 'negative').sum() / total * 100
        pct_neu = (chunk['label'] == 'neutral').sum() / total * 100
        segments.append({
            'segment': f"Phase {i+1}",
            'range': f"Comments {start+1}–{end}",
            'positive_pct': round(pct_pos, 1),
            'negative_pct': round(pct_neg, 1),
            'neutral_pct': round(pct_neu, 1),
            'total': total
        })
    temporal_df = pd.DataFrame(segments)
    print(f"\n[✓] Temporal evolution across 5 phases computed.")
    return temporal_df


# ─────────────────────────────────────────────
# 6. WORD FREQUENCY & STATISTICS
# ─────────────────────────────────────────────

def compute_statistics(comments: list[str], tokenized: list[list[str]]) -> dict:
    """Compute key corpus statistics."""
    flat = [t for tokens in tokenized for t in tokens]
    freq = Counter(flat)
    lengths = [len(t) for t in tokenized if t]
    stats = {
        'total_comments': len(comments),
        'total_tokens': len(flat),
        'unique_tokens': len(freq),
        'avg_comment_length': round(np.mean(lengths), 1),
        'median_comment_length': round(np.median(lengths), 1),
        'top_words': freq.most_common(20),
        'vocabulary_richness': round(len(freq) / len(flat) * 100, 1),
    }
    print(f"\n[✓] Corpus Statistics:")
    print(f"    Total comments:       {stats['total_comments']}")
    print(f"    Total tokens:         {stats['total_tokens']}")
    print(f"    Unique vocabulary:    {stats['unique_tokens']}")
    print(f"    Avg tokens/comment:   {stats['avg_comment_length']}")
    print(f"    Vocabulary richness:  {stats['vocabulary_richness']}%")
    return stats


# ─────────────────────────────────────────────
# 7. VISUALIZATIONS
# ─────────────────────────────────────────────

def plot_sentiment_distribution(sent_df: pd.DataFrame, output_path: str):
    dist = sent_df['label'].value_counts()
    colors = {'positive': '#2ecc71', 'neutral': '#95a5a6', 'negative': '#e74c3c'}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor('#1a1a2e')

    labels = [k for k in dist.index]
    values = [dist[k] for k in labels]
    bar_colors = [colors.get(k, '#aaaaaa') for k in labels]

    bars = ax1.bar(labels, values, color=bar_colors, edgecolor='white', linewidth=0.5)
    ax1.set_facecolor('#16213e')
    ax1.set_title('Sentiment Distribution (Count)', color='white', fontsize=14, pad=15)
    ax1.tick_params(colors='white')
    ax1.spines['bottom'].set_color('#444')
    ax1.spines['left'].set_color('#444')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 str(val), ha='center', color='white', fontsize=12)

    pct_values = [dist[k] / dist.sum() * 100 for k in labels]
    wedges, texts, autotexts = ax2.pie(
        pct_values, labels=[f'{l.title()}\n{v:.1f}%' for l, v in zip(labels, pct_values)],
        colors=bar_colors, autopct='', startangle=90,
        wedgeprops={'edgecolor': '#1a1a2e', 'linewidth': 2}
    )
    for text in texts:
        text.set_color('white')
    ax2.set_facecolor('#1a1a2e')
    ax2.set_title('Sentiment Distribution (%)', color='white', fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()
    print(f"[✓] Saved: {output_path}")


def plot_top_words(stats: dict, output_path: str):
    top_20 = stats['top_words'][:15]
    words = [shape_arabic_if_needed(w) for w, _ in top_20]
    counts = [c for _, c in top_20]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    
    gradient_colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(words)))
    bars = ax.barh(words[::-1], counts[::-1], color=gradient_colors, edgecolor='white', linewidth=0.3)
    for bar, val in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                str(val), va='center', color='white', fontsize=10)
    ax.set_title('Top 15 Most Frequent Words', color='white', fontsize=14, pad=15)
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('#444')
    ax.spines['left'].set_color('#444')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()
    print(f"[✓] Saved: {output_path}")


def plot_temporal_evolution(temporal_df: pd.DataFrame, output_path: str):
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    
    phases = temporal_df['segment'].tolist()
    ax.plot(phases, temporal_df['positive_pct'], 'o-', color='#2ecc71',
            linewidth=2.5, markersize=8, label='Positive %')
    ax.plot(phases, temporal_df['neutral_pct'], 's--', color='#95a5a6',
            linewidth=2, markersize=7, label='Neutral %')
    ax.plot(phases, temporal_df['negative_pct'], '^:', color='#e74c3c',
            linewidth=2, markersize=7, label='Negative %')
    
    ax.fill_between(phases, temporal_df['positive_pct'], alpha=0.1, color='#2ecc71')
    ax.set_title('Audience Sentiment Evolution Over Time', color='white', fontsize=14, pad=15)
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('#444')
    ax.spines['left'].set_color('#444')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(facecolor='#0f3460', labelcolor='white', framealpha=0.7)
    ax.set_ylabel('Percentage (%)', color='white')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()
    print(f"[✓] Saved: {output_path}")


def plot_topic_distribution(lda_model, doc_topic, topics, output_path: str):
    topic_prevalence = doc_topic.mean(axis=0)
    labels = [topics[i]['label'] for i in range(len(topics))]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    
    palette = ['#e94560', '#0f3460', '#533483', '#2ecc71', '#f39c12']
    bars = ax.bar(labels, topic_prevalence * 100, color=palette, edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, topic_prevalence * 100):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', color='white', fontsize=10)
    ax.set_title('Topic Prevalence Distribution (LDA)', color='white', fontsize=14, pad=15)
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('#444')
    ax.spines['left'].set_color('#444')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylabel('Average Topic Weight (%)', color='white')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()
    print(f"[✓] Saved: {output_path}")


# ─────────────────────────────────────────────
# 8. MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Text Mining: مسلسل حمديه - Facebook Comments Analysis")
    print("=" * 60)

    # Step 1: Load
    comments = load_comments('allcomments.txt')

    # Step 2: Preprocess
    normalized, tokenized = preprocess_pipeline(comments)

    # Step 3: Statistics
    stats = compute_statistics(comments, tokenized)

    # Step 4: Sentiment Analysis
    sent_df = run_sentiment_analysis(tokenized)

    # Step 5: Topic Modeling
    lda_model, vectorizer, doc_topic, topics = run_lda_topic_modeling(tokenized)

    # Step 6: Temporal Evolution
    temporal_df = simulate_temporal_evolution(comments, sent_df)
    print("\nTemporal breakdown:")
    print(temporal_df[['segment', 'positive_pct', 'neutral_pct', 'negative_pct']].to_string())

    # Step 7: Visualizations
    print("\n[→] Generating visualizations...")
    plot_sentiment_distribution(sent_df, 'sentiment_distribution.png')
    plot_top_words(stats, 'top_words.png')
    plot_temporal_evolution(temporal_df, 'temporal_evolution.png')
    plot_topic_distribution(lda_model, doc_topic, topics, 'topic_distribution.png')

    # Save results to JSON
    output = {
        'stats': {k: v if not isinstance(v, list) else [(w, c) for w, c in v]
                  for k, v in stats.items()},
        'sentiment': {
            'counts': sent_df['label'].value_counts().to_dict(),
            'percentages': (sent_df['label'].value_counts(normalize=True)*100).round(1).to_dict()
        },
        'topics': {str(k): v for k, v in topics.items()},
        'temporal': temporal_df.to_dict('records')
    }
    with open('results_summary.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("[✓] Analysis complete! Output files:")
    print("    - sentiment_distribution.png")
    print("    - top_words.png")
    print("    - temporal_evolution.png")
    print("    - topic_distribution.png")
    print("    - results_summary.json")
    print("=" * 60)


if __name__ == '__main__':
    main()
