"""API FastAPI qui sert le modèle de classification des réclamations.

Lancement : uvicorn api:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

# Chemin du modèle exporté (asset de release). Modifiable avec la variable MODELE_PATH.
MODELE_PATH = Path(os.environ.get("MODELE_PATH", "modele.pkl"))

modeles = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle une seule fois, au démarrage du serveur."""
    with open(MODELE_PATH, "rb") as f:
        modeles["classifieur"] = pickle.load(f)
    yield
    modeles.clear()


app = FastAPI(title="ZenAssist - API de classification", lifespan=lifespan)


class Reclamation(BaseModel):
    user_claim: str = Field(min_length=1)


class Etiquette(BaseModel):
    tag: str


@app.post("/tags", response_model=Etiquette)
def predire_tag(reclamation: Reclamation):
    """Retourne la catégorie prédite pour une réclamation."""
    tag = modeles["classifieur"].predict([reclamation.user_claim])[0]
    return {"tag": str(tag)}