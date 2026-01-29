import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, AllChem
import umap
import joblib
from sklearn.preprocessing import StandardScaler

def get_features_combined(df):
    mols = [Chem.MolFromSmiles(s) for s in df['smiles']]
    
    # 1. RDKit Fingerprints
    rdkit_fps = np.array([np.array(Chem.RDKFingerprint(m)) if m else np.zeros((2048,)) for m in mols])
    
    # 2. Topological Torsion Fingerprints
    torsion_features = []
    for m in mols:
        if m is None:
            torsion_features.append(np.zeros((2048,)))
            continue
        fp = rdMolDescriptors.GetTopologicalTorsionFingerprint(m)
        bit_vec = np.zeros((2048,), dtype=np.int8)
        for i, v in fp.GetNonzeroElements().items():
            bit_vec[i % 2048] = v
        torsion_features.append(bit_vec)
    torsion_fps = np.array(torsion_features)
    
    return np.hstack([rdkit_fps, torsion_fps])

if __name__ == "__main__":
    df = pd.read_csv('data/training_data.csv')
    y = df['ACTIVITY'].values
    
    print("Генеруємо комбіновані дескриптори...")
    X_combined = get_features_combined(df)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_combined) 
    
    reducer = umap.UMAP(
        n_neighbors=15, 
        min_dist=0.1, 
        metric='euclidean', 
        random_state=42
    )
    
    embedding = reducer.fit_transform(X_scaled)
    
    np.save('data/umap_embeddings.npy', embedding)
    np.save('data/activity_labels.npy', y)
    joblib.dump(reducer, 'data/umap_model.joblib')
    joblib.dump(scaler, 'data/umap_scaler.joblib') 