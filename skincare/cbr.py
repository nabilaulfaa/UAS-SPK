import pandas as pd
import numpy as np

# Skin type scoring table (user_type -> product_skin_type -> score)
SKIN_TYPE_SCORE = {
    'oily': {'oily':1.0, 'all':0.8, 'combination':0.6, 'normal':0.4, 'dry':0.0, 'sensitive':0.2},
    'dry': {'dry':1.0, 'all':0.8, 'combination':0.6, 'normal':0.4, 'oily':0.0, 'sensitive':0.3},
    'sensitive': {'sensitive':1.0, 'all':0.7, 'normal':0.5, 'combination':0.4, 'dry':0.3, 'oily':0.0},
    'combination': {'combination':1.0, 'all':0.8, 'oily':0.6, 'dry':0.6, 'normal':0.5, 'sensitive':0.4},
    'normal': {'normal':1.0, 'all':0.8, 'combination':0.6, 'dry':0.5, 'oily':0.4, 'sensitive':0.3},
    'all': {'all':1.0, 'normal':0.9, 'combination':0.9, 'oily':0.8, 'dry':0.8, 'sensitive':0.7}
}

# Concern -> helpful ingredient keywords mapping (simple)
CONCERN_INGREDIENTS = {
    'acne': ['salicylic','niacinamide','tea tree','benzoyl','acid','salicyl','bha','retinol'],
    'dull': ['vitamin c','niacinamide','glycolic','aha','arbutin','licorice','bright','glutathione'],
    'redness': ['aloe','glycerin','centella','cica','calendula','ceramide','niacinamide','panthenol'],
    'pores': ['niacinamide','salicylic','clay','bha','retinol','exfoliat'],
    'hydration': ['hyaluronic','glycerin','squalane','ceramide','aloe','moistur']
}

def normalize_text(s):
    if pd.isna(s):
        return ''
    return str(s).lower()

def ingredient_score(user_concern, product_ingredient):
    """Return a score [0..1] based on whether product ingredient matches concern keywords."""
    if not user_concern or pd.isna(product_ingredient):
        return 0.0
    prod = normalize_text(product_ingredient)
    keywords = CONCERN_INGREDIENTS.get(user_concern, [])
    for kw in keywords:
        if kw in prod:
            return 1.0
    # partial matching check
    for kw in keywords:
        if kw.split()[0] in prod:
            return 0.6
    return 0.0

def price_score(user_budget, price, max_price=300.0):
    """Normalize price (Price in USD expected) and return similarity wrt user budget."""
    try:
        p = float(price)
    except Exception:
        return 0.0
    if not user_budget or user_budget <= 0:
        return 0.0
    diff = abs(user_budget - p)
    score = 1 - (diff / max_price)
    if score < 0:
        score = 0.0
    return score

def skin_type_score(user_skin_type, product_skin_type):
    user = normalize_text(user_skin_type)
    prod = normalize_text(product_skin_type)
    table = SKIN_TYPE_SCORE.get(user, {})
    return table.get(prod, 0.0)

def similarity_score(user, product, max_price=300.0, weights=None):
    """Compute overall similarity between user dict and product (pd.Series)
    user: {'skin_type','concern','budget','cruelty_free'}
    product: pandas Series row
    """
    if weights is None:
        weights = {'skin':0.45, 'ingredient':0.35, 'price':0.15, 'cruelty':0.05}

    st_score = skin_type_score(user.get('skin_type','all'), product.get('Skin_Type','all'))
    ingr_score = ingredient_score(user.get('concern',''), product.get('Main_Ingredient',''))
    pr_score = price_score(user.get('budget',0), product.get('Price_USD',0), max_price=max_price)
    cru_score = 0.0
    if user.get('cruelty_free') is not None:
        prod_cf = product.get('Cruelty_Free', False)
        if pd.isna(prod_cf):
            cru_score = 0.0
        else:
            cru_score = 1.0 if bool(prod_cf) == bool(user.get('cruelty_free')) else 0.0

    total = weights['skin']*st_score + weights['ingredient']*ingr_score + weights['price']*pr_score + weights['cruelty']*cru_score
    return float(total)

def recommend(user, df, k=5, max_price=300.0, weights=None):
    df = df.copy()
    df['similarity'] = df.apply(lambda row: similarity_score(user, row, max_price=max_price, weights=weights), axis=1)
    df = df.sort_values('similarity', ascending=False)
    return df.head(k)
