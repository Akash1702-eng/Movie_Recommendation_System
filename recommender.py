import pandas as pd
import numpy as np
import ast, re, os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "movies_clean.csv")

def _safe_list(val):
    if isinstance(val, list):
        return val
    try:
        return ast.literal_eval(val)
    except Exception:
        return []


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["keywords_list"] = df["keywords_list"].apply(_safe_list)
    df["cast_list"]     = df["cast_list"].apply(_safe_list)
    df["overview"]      = df["overview"].fillna("")
    df["tagline"]       = df["tagline"].fillna("")
    df["director"]      = df["director"].fillna("Unknown")
    df["genres_str"]    = df["genres_str"].fillna("")
    df["year"]          = df["year"].fillna(0).astype(int)
    df["budget"]        = df["budget"].fillna(0).astype(float)
    df["revenue"]       = df["revenue"].fillna(0).astype(float)
    df["runtime"]       = df["runtime"].fillna(0).astype(float)

    # Bayesian weighted rating
    C = df["vote_average"].mean()
    m = df["vote_count"].quantile(0.25)
    df["weighted_rating"] = (
        df["vote_count"] / (df["vote_count"] + m) * df["vote_average"]
        + m / (df["vote_count"] + m) * C
    ).round(3)

    df = df.reset_index(drop=True)
    return df

class ContentRecommender:
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self._build()

    def _build(self):
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20_000,
            stop_words="english",
            sublinear_tf=True,
            min_df=2,
        )
        tfidf = vec.fit_transform(self.df["soup"])
        self.sim = cosine_similarity(tfidf, tfidf)
        self._title_idx = pd.Series(
            self.df.index,
            index=self.df["title"].str.lower().str.strip()
        )
        self._id_idx = pd.Series(self.df.index, index=self.df["id"])

    def search_titles(self, query: str, top: int = 8) -> list:
        q = query.lower().strip()
        exact    = [t for t in self._title_idx.index if t == q]
        starts   = [t for t in self._title_idx.index if t.startswith(q) and t not in exact]
        contains = [t for t in self._title_idx.index if q in t and t not in exact and t not in starts]
        merged   = exact + starts + contains
        idxs     = [self._title_idx[t] for t in merged[:top]]
        return self.df.loc[idxs, "title"].tolist()

    def get_movie(self, title: str):
        matches = self.df[self.df["title"].str.lower().str.strip() == title.lower().strip()]
        if matches.empty:
            matches = self.df[self.df["title"].str.lower().str.contains(
                re.escape(title.lower()), regex=True, na=False)]
        if matches.empty:
            return None
        row = matches.sort_values("vote_count", ascending=False).iloc[0]
        return row.to_dict()

    def recommend(
        self,
        title: str,
        n: int = 10,
        min_votes: int = 50,
        genre_filter=None,
        year_range=None,
        weighted: bool = False,
    ) -> pd.DataFrame:
        movie = self.get_movie(title)
        if movie is None:
            return pd.DataFrame()

        seed_idx = int(self.df[self.df["id"] == movie["id"]].index[0])
        scores   = list(enumerate(self.sim[seed_idx]))
        scores   = sorted(scores, key=lambda x: x[1], reverse=True)
        scores   = [(i, s) for i, s in scores if i != seed_idx]

        rows = []
        for idx, cos_score in scores:
            row = self.df.iloc[idx]
            if row["vote_count"] < min_votes:
                continue
            if genre_filter and genre_filter.lower() not in row["genres_str"].lower():
                continue
            if year_range:
                yr = int(row["year"]) if row["year"] else 0
                if not (year_range[0] <= yr <= year_range[1]):
                    continue

            final_score = (
                0.65 * cos_score + 0.35 * (row["weighted_rating"] / 10.0)
                if weighted else cos_score
            )

            cast = row["cast_list"]
            rows.append({
                "title":           row["title"],
                "year":            int(row["year"]) if row["year"] else None,
                "genres":          row["genres_str"],
                "director":        row["director"],
                "cast":            ", ".join(cast[:3]) if isinstance(cast, list) else "",
                "vote_average":    round(float(row["vote_average"]), 1),
                "vote_count":      int(row["vote_count"]),
                "weighted_rating": round(float(row["weighted_rating"]), 2),
                "similarity":      round(float(cos_score), 4),
                "final_score":     round(float(final_score), 4),
                "overview":        str(row["overview"])[:200] + ("…" if len(str(row["overview"])) > 200 else ""),
                "tagline":         str(row["tagline"]),
                "popularity":      round(float(row["popularity"]), 1),
            })
            if len(rows) >= n:
                break

        return pd.DataFrame(rows)

    def get_all_genres(self) -> list:
        genres = set()
        for g_str in self.df["genres_str"]:
            for g in str(g_str).split("|"):
                if g.strip():
                    genres.add(g.strip())
        return sorted(genres)

    def get_all_directors(self, top: int = 100) -> list:
        return self.df["director"].value_counts().head(top).index.tolist()

    def director_films(self, director: str) -> pd.DataFrame:
        mask = self.df["director"].str.lower() == director.lower()
        return (
            self.df[mask][["title", "year", "genres_str", "vote_average",
                            "vote_count", "weighted_rating", "overview"]]
            .sort_values("weighted_rating", ascending=False)
            .reset_index(drop=True)
        )

    def similar_by_genre(self, genre: str, n: int = 20) -> pd.DataFrame:
        mask = self.df["genres_str"].str.contains(genre, case=False, na=False)
        return (
            self.df[mask]
            .sort_values("weighted_rating", ascending=False)
            .head(n)[["title", "year", "genres_str", "director",
                       "vote_average", "vote_count", "weighted_rating"]]
            .reset_index(drop=True)
        )

def eda_summary(df: pd.DataFrame) -> dict:
    genre_counts = {}
    for g_str in df["genres_str"]:
        for g in str(g_str).split("|"):
            if g.strip():
                genre_counts[g.strip()] = genre_counts.get(g.strip(), 0) + 1

    kw_counts = {}
    for kw_list in df["keywords_list"]:
        if isinstance(kw_list, list):
            for k in kw_list:
                kw_counts[k] = kw_counts.get(k, 0) + 1
    top_keywords = dict(sorted(kw_counts.items(), key=lambda x: x[1], reverse=True)[:25])

    lang_counts    = df["original_language"].value_counts().head(15).to_dict()
    top_directors  = df["director"].value_counts().head(20).to_dict()

    df2 = df[df["year"] > 0].copy()
    df2["decade"] = (df2["year"] // 10 * 10).astype(str) + "s"
    decade_counts = df2.groupby("decade")["title"].count().to_dict()

    vote_bins = (
        pd.cut(df["vote_average"], bins=np.arange(0, 10.5, 0.5))
        .value_counts().sort_index()
    )
    vote_dist = {str(k): int(v) for k, v in vote_bins.items()}

    top_movies = (
        df[df["vote_count"] >= 500]
        .nlargest(10, "weighted_rating")[
            ["title", "year", "genres_str", "vote_average", "vote_count", "weighted_rating", "director"]
        ]
        .reset_index(drop=True)
    )

    top_popular = (
        df.nlargest(10, "popularity")[
            ["title", "year", "popularity", "vote_average", "genres_str"]
        ]
        .reset_index(drop=True)
    )

    return {
        "n_movies":      len(df),
        "n_genres":      len(genre_counts),
        "n_directors":   df["director"].nunique(),
        "n_languages":   df["original_language"].nunique(),
        "avg_rating":    round(df["vote_average"].mean(), 2),
        "median_rating": round(df["vote_average"].median(), 2),
        "total_votes":   int(df["vote_count"].sum()),
        "year_min":      int(df2["year"].min()),
        "year_max":      int(df2["year"].max()),
        "avg_runtime":   round(df[df["runtime"] > 0]["runtime"].mean(), 1),
        "genre_counts":  genre_counts,
        "top_keywords":  top_keywords,
        "lang_counts":   lang_counts,
        "top_directors": top_directors,
        "decade_counts": decade_counts,
        "vote_dist":     vote_dist,
        "top_movies":    top_movies,
        "top_popular":   top_popular,
        "budget_df":     df[df["budget"] > 1_000_000],
        "revenue_df":    df[df["revenue"] > 1_000_000],
        "df":            df,
    }


def bootstrap():
    df  = load_data()
    cb  = ContentRecommender(df)
    eda = eda_summary(df)
    return df, cb, eda