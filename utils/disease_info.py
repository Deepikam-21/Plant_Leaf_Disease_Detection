# keyword: (description, treatment and prevention)
FUNGAL = "Remove infected leaves, improve airflow, avoid wetting foliage, and use a locally approved fungicide."
VIRAL = "No cure. Remove infected plants, control insect vectors, disinfect tools and use resistant varieties."
BACTERIAL = "Use clean seed, avoid handling wet plants, remove debris; copper sprays may limit spread."
INFO = {
    "healthy": ("No disease pattern detected.", "Keep up regular watering, nutrition and scouting."),
    "scab": ("Fungus causing olive-brown scabby spots.", FUNGAL),
    "black rot": ("Fungal dark lesions on leaves and fruit.", FUNGAL),
    "rust": ("Fungus producing orange or brown pustules.", FUNGAL),
    "powdery mildew": ("White powdery fungal growth.", FUNGAL),
    "gray leaf spot": ("Rectangular grey-tan fungal lesions.", FUNGAL + " Rotate crops."),
    "northern leaf blight": ("Long cigar-shaped fungal lesions.", FUNGAL + " Use resistant hybrids."),
    "esca": ("Grapevine trunk disease causing striped leaves.", "Prune out diseased wood, protect pruning wounds, consult an expert."),
    "isariopsis": ("Fungal brown leaf spots on grape.", FUNGAL),
    "haunglongbing": ("Citrus greening: bacterial disease spread by psyllids.", "No cure. Report it, remove infected trees and control psyllids."),
    "bacterial spot": ("Small dark water-soaked bacterial spots.", BACTERIAL),
    "early blight": ("Fungal spots with concentric rings.", FUNGAL + " Rotate crops."),
    "late blight": ("Fast-spreading water mould with dark wet patches.", "Destroy infected plants promptly and apply a recommended protective fungicide."),
    "scorch": ("Purple-brown spots that dry the leaf edges.", FUNGAL),
    "leaf mold": ("Yellow patches with mould underneath; favoured by humidity.", FUNGAL),
    "septoria": ("Many small spots with pale centres.", FUNGAL),
    "spider mite": ("Mite damage causing speckling and webbing.", "Wash leaves, encourage predators, use a miticide or horticultural oil."),
    "target spot": ("Fungal ringed brown spots.", FUNGAL),
    "curl virus": ("Whitefly-borne virus causing yellow curled leaves.", VIRAL),
    "mosaic virus": ("Virus causing mottled, distorted leaves.", VIRAL),
}

def get_info(label):
    text = label.split("___")[-1].replace("_", " ").lower()
    for key, value in INFO.items():
        if key in text:
            return value
    return ("No information available for this class.", "Consult an agricultural expert.")
