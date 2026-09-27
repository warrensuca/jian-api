from fastapi import FastAPI, HTTPException, Request, Response
import pandas as pd
import numpy as np
import ast
import joblib 
from typing import Optional, Dict
import os
from starlette.middleware.base import BaseHTTPMiddleware
import time
from collections import defaultdict
import re
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer


app = FastAPI(title="Recipe Recommendation API")

#middleware

class CustomMiddleWare(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        self.rate_limit_records: Dict[str, float] = defaultdict(float)
        # Define paths to exempt from rate limiting
        self.exempt_paths = {"/docs", "/redoc", "/openapi.json", "/favicon.png"}
    
    async def log_message(self, message: str):
        print(message)

    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        # Skip rate limiting for docs and images
        if path in self.exempt_paths or path.startswith("/images"):
            return await call_next(request)

        forwarded = request.headers.get("x-forwarded-for")
        client_ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
        current_time = time.time()

        if current_time - self.rate_limit_records[client_ip] < 0.5:
            return Response(content="Rate limit exceeded", status_code=429)

        self.rate_limit_records[client_ip] = current_time

        await self.log_message(f"Request to {path}")

        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time

        response.headers["X-Process-Time"] = str(process_time)

        await self.log_message(f"Response for {path} took {process_time} seconds")

        return response

app.add_middleware(CustomMiddleWare)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allows all origins 
    allow_credentials=True,
    allow_methods=["*"],  # allows all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # allows all headers
)
#load data and models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


csv_path = os.path.join(BASE_DIR, "../clustering/clustered_recipes.csv")

images_csv_path = os.path.join(BASE_DIR, "../cleaning/cleaned_image_links.csv")
scaler_path = os.path.join(BASE_DIR, "../clustering/scaler.joblib")
kmeans_path = os.path.join(BASE_DIR, "../clustering/kmeans.joblib")
recipe_embeddings_path = os.path.join(BASE_DIR, "../embeddings/recipe_embeddings.npy")
canonical_embeddings_path = os.path.join(BASE_DIR, "../embeddings/canonical_embeddings.npy")
canonical_ingredients_path = os.path.join(BASE_DIR, "../embeddings/canonical_ingredients.csv")


df = pd.read_csv(csv_path)
df_images = pd.read_csv(images_csv_path)
df_images = df_images.fillna('')
df_canonical = pd.read_csv(canonical_ingredients_path)

# Pre-index images for fast and comprehensive matching
clean_images = []
for u in df_images['url']:
    url_str = str(u).strip()
    if url_str:
        filename = url_str.split('/')[-1].lower()
        clean_images.append((url_str.lower(), filename, url_str))

def find_recipe_image(name: str) -> str:
    if not name:
        return ""
    c_lower = str(name).strip().lower()

    # 1. Exact slug match in URL
    for u_low, _, orig in clean_images:
        if c_lower in u_low:
            return orig

    # 2. Singular / Plural (remove trailing s)
    if c_lower.endswith('s'):
        c_no_s = c_lower[:-1]
        for u_low, _, orig in clean_images:
            if c_no_s in u_low:
                return orig

    # 3. Handle underscores vs hyphens
    slug_alt = c_lower.replace('-', '_')
    for u_low, _, orig in clean_images:
        if slug_alt in u_low:
            return orig

    # 4. Strip common prefixes
    for prefix in ('chinese-', 'cantonese-', 'sichuan-', 'easy-', 'homemade-'):
        if c_lower.startswith(prefix):
            trimmed = c_lower[len(prefix):]
            for u_low, _, orig in clean_images:
                if trimmed in u_low:
                    return orig

    # 5. Token matching against image filename
    tokens = [t.rstrip('s') for t in re.split(r'[-_]', c_lower) if len(t) > 2 and t not in ('recipe', 'style')]
    if len(tokens) >= 2:
        best_u = ""
        best_count = 0
        for u_low, fn, orig in clean_images:
            match_count = sum(1 for t in tokens if t in fn)
            if match_count == len(tokens):
                return orig
            elif match_count > best_count and match_count >= 2:
                best_count = match_count
                best_u = orig
        if best_count >= len(tokens) - 1 and best_count >= 2:
            return best_u

    return ""

df["image_url"] = [find_recipe_image(name) for name in df["Name"]]

scaler = joblib.load(scaler_path) 
kmeans = joblib.load(kmeans_path)
recipe_embeddings = np.load(recipe_embeddings_path)
canonical_embeddings = np.load(canonical_embeddings_path)
canonical_norms = np.linalg.norm(canonical_embeddings, axis=1)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

df = df.rename(columns={"Saturated Fat": "Saturated_Fat", "Scaled_Saturated Fat": "Scaled_Saturated_Fat"})

nutrition_features = [
    "Calories", "Carbohydrates", "Protein", "Fat", 
    "Saturated_Fat", "Sodium", "Sugar"
]

scaled_features = [
    "Scaled_Calories", "Scaled_Carbohydrates", "Scaled_Protein", 
    "Scaled_Fat", "Scaled_Saturated_Fat", "Scaled_Sodium", "Scaled_Sugar"
]


scaled_nutrition = df[scaled_features].to_numpy()


dataset_medians = df[nutrition_features].median().to_numpy()

std_protein = float(df_canonical['Protein'].std() or 1.0)
std_calories = float(df_canonical['Calories'].std() or 1.0)
std_carbs = float(df_canonical['Carbohydrates'].std() or 1.0)


#helper functions

async def parse_ingredients(value):
    try:
        ingredients = ast.literal_eval(value)
        if isinstance(ingredients, list):
            return set(str(x).strip().lower() for x in ingredients)
        return set()
    except:
        return set()

async def jaccard_similarity(set_a, set_b):
    union = set_a | set_b
    if len(union) == 0:
        return 0
    return len(set_a & set_b) / len(union)

async def ingredients_similarity(index_a, index_b):
    a = recipe_embeddings[index_a]
    b = recipe_embeddings[index_b]
    
    return np.dot(a,b) / (np.norm(a)*np.norm(b)) #cosine similarity
    
async def nutrition_similarity(index_a, index_b):
    distance = np.linalg.norm(scaled_nutrition[index_a] - scaled_nutrition[index_b])
    return 1 / (1 + distance)



async def recipe_similarity(index_a, index_b):
    nutrition_score = nutrition_similarity(index_a, index_b)
    ingredient_score = ingredients_similarity(index_a, index_b)
    
    return (0.7 * nutrition_score) + (0.3 * ingredient_score)


# endpoints


@app.get("/")
async def root():
    return {"message": "Recipe Recommendation API"}


@app.get("/clusters")
async def get_clusters():
    clusters = (
        df.groupby(["Cluster", "Cluster_Name"])
        .size()
        .reset_index(name="Recipe_Count")
    )
    return clusters.to_dict("records")


@app.get("/clusters/{cluster_id}")
async def get_cluster_recipes(cluster_id: int):
    recipes = df[df["Cluster"] == cluster_id]
    if len(recipes) == 0:
        raise HTTPException(status_code=404, detail="Cluster not found")

    columns_to_return = ["Name", "image_url", "Ingredients_List", "Procedure", "Cluster_Name", "Cluster"] + nutrition_features
    return recipes[columns_to_return].to_dict("records")

@app.get("/recipes")
async def get_all_recipes():
    return df.to_dict("records")

@app.get("/recipes/{recipe_name}")
async def get_recipe(recipe_name: str):
    recipe = df[df["Name"] == recipe_name]
    if len(recipe) == 0:
        raise HTTPException(status_code=404, detail="Recipe not found")
    return recipe.iloc[0].to_dict()

@app.get("/images")
async def get_all_images():
    print(df_images)
    return df_images.to_dict("records")

@app.get("/images/{image_name}")
async def get_image(image_name: str):

    clean_name = image_name.strip()
    

    image = df_images[df_images['url'].str.contains(
        clean_name, 
        case=False,   # ignores upper/lowercase differences
        na=False,     # prevents errors if there are empty rows in the dataframe
        regex=False   # treats the input as a literal string, not a regex pattern
    )]
    
    if len(image) == 0 and clean_name.lower().endswith('s'):
        image = df_images[df_images['url'].str.contains(
            clean_name[:-1], 
            case=False, 
            na=False, 
            regex=False
        )]
        
    if len(image) > 0:
        return image.iloc[0].to_dict()

    fallback_url = find_recipe_image(clean_name)
    if fallback_url:
        return {"url": fallback_url, "source": ""}

    raise HTTPException(status_code=404, detail="Image not found")

@app.get("/recommend/{recipe_name}")
async def recommend(recipe_name: str):
    matches = df[df["Name"] == recipe_name]
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail="Recipe not found")

    recipe_index = matches.index[0]
    cluster_id = df.iloc[recipe_index]["Cluster"]
    cluster_indices = df[df["Cluster"] == cluster_id].index

    recommendations = []
    for idx in cluster_indices:
        if idx == recipe_index:
            continue
        score = recipe_similarity(recipe_index, idx)
        recommendations.append({
            "Name": df.iloc[idx]["Name"],
            "Cluster": int(df.iloc[idx]["Cluster"]),
            "Similarity": float(score),
            "image_url": df.iloc[idx]["image_url"]
        })

    recommendations = sorted(recommendations, key=lambda x: x["Similarity"], reverse=True)
    return recommendations[:10]


@app.get("/nearest-cluster/{recipe_name}")
async def nearest_cluster(recipe_name: str):
    recipe = df[df["Name"] == recipe_name]

    if len(recipe) == 0:
        raise HTTPException(status_code=404, detail="Recipe not found")

    recipe = recipe.iloc[0]
    recipe_vector = np.array([
        recipe["Scaled_Calories"], recipe["Scaled_Carbohydrates"],
        recipe["Scaled_Protein"], recipe["Scaled_Fat"],
        recipe["Scaled_Saturated_Fat"], recipe["Scaled_Sodium"], recipe["Scaled_Sugar"]
    ]).reshape(1, -1)

    
    best_cluster = int(kmeans.predict(recipe_vector)[0])

    cluster_name = df[df["Cluster"] == best_cluster].iloc[0]["Cluster_Name"]

    return {
        "cluster": best_cluster,
        "cluster_name": cluster_name
    }


@app.get("/recommend-by-nutrition")
async def recommend_by_nutrition(
    calories: Optional[float] = None,
    carbohydrates: Optional[float] = None,
    protein: Optional[float] = None,
    fat: Optional[float] = None,
    saturated_fat: Optional[float] = None,
    sodium: Optional[float] = None,
    sugar: Optional[float] = None,
):
    user_values = {
        "Calories": calories, "Carbohydrates": carbohydrates,
        "Protein": protein, "Fat": fat,
        "Saturated_Fat": saturated_fat, "Sodium": sodium, "Sugar": sugar,
    }

    #track which features the user actually provided
    provided_mask = []
    user_array = dataset_medians.copy() # start with median placeholders

    for i, feature in enumerate(nutrition_features):
        if user_values[feature] is not None:
            user_array[i] = user_values[feature]
            provided_mask.append(True)
        else:
            provided_mask.append(False)

    if not any(provided_mask):
        raise HTTPException(status_code=400, detail="Provide at least one nutrition value.")

    
    scaled_user_input = scaler.transform(user_array.reshape(1, -1))[0]

    # vectorized distacne calculation
    
    dataset_relevant_features = scaled_nutrition[:, provided_mask]
    user_relevant_features = scaled_user_input[provided_mask]

    
    diff = dataset_relevant_features - user_relevant_features
    distances = np.linalg.norm(diff, axis=1)

    
    # np.argsort returns the row indices sorted by closest distance
    top_indices = np.argsort(distances)[:10] 

    recommendations = []
    for idx in top_indices:
        row = df.iloc[idx]
        recommendations.append({
            "Name": row["Name"],
            "Cluster": int(row["Cluster"]),
            "Cluster_Name": row["Cluster_Name"],
            "Distance": float(distances[idx]),
            "image_url": row["image_url"]
        })

    return recommendations
@app.get("/recommend-by-weighted_nutrition")
async def recommend_by_weighted_nutrition(
    calories: Optional[float] = None,
    carbohydrates: Optional[float] = None,
    protein: Optional[float] = None,
    fat: Optional[float] = None,
    saturated_fat: Optional[float] = None,
    sodium: Optional[float] = None,
    sugar: Optional[float] = None,
):
    user_values = {
        "Calories": calories, "Carbohydrates": carbohydrates,
        "Protein": protein, "Fat": fat,
        "Saturated_Fat": saturated_fat, "Sodium": sodium, "Sugar": sugar,
    }

    #track which features the user actually provided
    provided_mask = []
    user_array = dataset_medians.copy() # start with median placeholders

    for i, feature in enumerate(nutrition_features):
        if user_values[feature] is not None:
            user_array[i] = user_values[feature]
            provided_mask.append(True)
        else:
            provided_mask.append(False)

    if not any(provided_mask):
        raise HTTPException(status_code=400, detail="Provide at least one nutrition value.")

    
    scaled_user_input = scaler.transform(user_array.reshape(1, -1))[0]

    # vectorized distacne calculation
    
    #dataset_relevant_features = scaled_nutrition[:, provided_mask]
    #user_relevant_features = scaled_user_input[provided_mask]

    weights = np.array([
        2.5,  # Calories
        2,   # Carbs
        2,   # Protein
        1.5,   # Fat
        0.8,   # Saturated Fat
        1.0,   # Sodium
        1.0    # Sugar
    ])
    selected_weights = weights[provided_mask]
    
    diff = scaled_nutrition[:, provided_mask] - scaled_user_input[provided_mask]

    distances = np.sqrt(
        np.sum(
            selected_weights * diff**2,
            axis=1
        )
    )

    
    # np.argsort returns the row indices sorted by closest distance
    top_indices = np.argsort(distances)[:10] 

    recommendations = []
    for idx in top_indices:
        row = df.iloc[idx]
        recommendations.append({
            "Name": row["Name"],
            "Cluster": int(row["Cluster"]),
            "Cluster_Name": row["Cluster_Name"],
            "Distance": float(distances[idx]),
            "image_url": row["image_url"]
        })

    return recommendations


def recommend_healthier_ingredients_helper(
    ingredient_name: str,
    goal: str,
    similarity_weight: float = 0.5,
    top_k: int = 10
):
    clean_name = ingredient_name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Ingredient name must not be empty.")

    # Encode query using SentenceTransformer
    query_vec = embedding_model.encode([clean_name])[0]
    query_norm = np.linalg.norm(query_vec)
    if query_norm == 0:
        raise HTTPException(status_code=400, detail="Invalid ingredient vector.")

    # Cosine similarities against canonical ingredients
    sims = np.dot(canonical_embeddings, query_vec) / (canonical_norms * query_norm + 1e-9)

    # Establish baseline target macros from nearest database match
    target_idx = int(np.argmax(sims))
    target_row = df_canonical.iloc[target_idx]

    w = max(0.0, min(1.0, float(similarity_weight)))

    # Words from user query to exclude to prevent self-substitutions (e.g. 'garlic', 'pork')
    query_tokens = set(w.lower() for w in re.split(r'[\s,/\-\(\)]+', clean_name) if len(w) > 2)

    # Candidate pool: sorted nearest neighbors
    sorted_candidates = np.argsort(sims)[::-1]

    results = []
    seen_heads = set()

    for idx in sorted_candidates:
        if idx == target_idx:
            continue
        c_row = df_canonical.iloc[idx]
        c_name = str(c_row['name'])
        c_tokens = set(w.lower() for w in re.split(r'[\s,/\-\(\)]+', c_name) if len(w) > 2)

        # 1. Filter morphological duplicates of target
        if query_tokens.intersection(c_tokens):
            continue

        sim = float(sims[idx])
        if sim < 0.30:
            break

        # 2. Avoid duplicate variations of the same alternative (e.g. 5 kinds of onion)
        head_token = c_name.lower().split()[0].replace(',', '')
        if head_token in seen_heads:
            continue

        # 3. Macro delta and score calculation
        if goal == 'higher_protein':
            delta = float(c_row['Protein'] - target_row['Protein'])
            if delta <= 0:
                continue
            health_score = float(1.0 / (1.0 + np.exp(-delta / std_protein)))
            target_val = float(target_row['Protein'])
            alt_val = float(c_row['Protein'])
            unit = "g"
        elif goal == 'lower_calorie':
            delta = float(target_row['Calories'] - c_row['Calories'])
            if delta <= 0:
                continue
            health_score = float(1.0 / (1.0 + np.exp(-delta / std_calories)))
            target_val = float(target_row['Calories'])
            alt_val = float(c_row['Calories'])
            unit = "kcal"
        elif goal == 'lower_carb':
            delta = float(target_row['Carbohydrates'] - c_row['Carbohydrates'])
            if delta <= 0:
                continue
            health_score = float(1.0 / (1.0 + np.exp(-delta / std_carbs)))
            target_val = float(target_row['Carbohydrates'])
            alt_val = float(c_row['Carbohydrates'])
            unit = "g"
        else:
            raise HTTPException(status_code=400, detail="Invalid health goal specified.")

        seen_heads.add(head_token)
        balanced_score = float(w * sim + (1.0 - w) * health_score)

        results.append({
            "Ingredient": c_name,
            "Food_Group": c_row['Food Group'],
            "Similarity": round(sim, 4),
            "Health_Score": round(health_score, 4),
            "Balanced_Score": round(balanced_score, 4),
            "Target_Nutritional_Value": target_val,
            "Alternative_Nutritional_Value": alt_val,
            "Health_Improvement": round(delta, 2),
            "Unit": unit
        })

        if len(results) >= top_k:
            break

    results.sort(key=lambda x: x["Balanced_Score"], reverse=True)
    return {
        "Target_Query": clean_name,
        "Target_Ingredient": target_row['name'],
        "Target_Food_Group": target_row['Food Group'],
        "Goal": goal,
        "Similarity_Weight": w,
        "Serving_Basis": "per 100g",
        "Recommendations": results[:top_k]
    }


@app.get("/healthier/higher-protein/{ingredient_name}")
async def get_higher_protein_alternative(
    ingredient_name: str,
    similarity_weight: Optional[float] = 0.5,
    top_k: Optional[int] = 10
):
    return recommend_healthier_ingredients_helper(ingredient_name, "higher_protein", similarity_weight, top_k)


@app.get("/healthier/lower-calorie/{ingredient_name}")
async def get_lower_calorie_alternative(
    ingredient_name: str,
    similarity_weight: Optional[float] = 0.5,
    top_k: Optional[int] = 10
):
    return recommend_healthier_ingredients_helper(ingredient_name, "lower_calorie", similarity_weight, top_k)


@app.get("/healthier/lower-carb/{ingredient_name}")
async def get_lower_carb_alternative(
    ingredient_name: str,
    similarity_weight: Optional[float] = 0.5,
    top_k: Optional[int] = 10
):
    return recommend_healthier_ingredients_helper(ingredient_name, "lower_carb", similarity_weight, top_k)