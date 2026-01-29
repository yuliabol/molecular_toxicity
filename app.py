import streamlit as st
import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, AllChem, rdMolDescriptors
from streamlit_ketcher import st_ketcher
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import joblib

from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Draw import SimilarityMaps

tautomer_enum = rdMolStandardize.TautomerEnumerator()
uncharger = rdMolStandardize.Uncharger()

def standardize_input(smiles):
    smiles = smiles.strip()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    try:
        frags = Chem.GetMolFrags(mol, asMols=True)
        mol = max(frags, key=lambda m: m.GetNumAtoms())
        mol = uncharger.uncharge(mol)
        mol = tautomer_enum.Canonicalize(mol)
        return mol
    except Exception as e:
        print(f"Standardization error: {e}")
        return None


@st.cache_resource
def load_assets():
    try:
        model = joblib.load('data/xgb_cardio_model.joblib')
        umap_reducer = joblib.load('data/umap_model.joblib')
        umap_scaler = joblib.load('data/umap_scaler.joblib')
        bg_coords = np.load('data/umap_embeddings.npy')
        bg_labels = np.load('data/activity_labels.npy')
        return model, umap_reducer, umap_scaler, bg_coords, bg_labels
    except Exception as e:
        st.error(f"Помилка завантаження: {e}")
        return None

assets = load_assets()
if assets:
    model, reducer, umap_scaler, bg_coords, bg_labels = assets
    assets_loaded = True
else:
    assets_loaded = False

def get_fingerprint(mol):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    return np.array(fp).reshape(1, -1)

def get_combined_features(mol):
    """Генерація 4096 дескрипторів (RDKit + Torsion)."""
    rdkit_fp = np.array(Chem.RDKFingerprint(mol))
    fp_torsion = rdMolDescriptors.GetTopologicalTorsionFingerprint(mol)
    torsion_fp = np.zeros((2048,), dtype=np.int8)
    for i, v in fp_torsion.GetNonzeroElements().items():
        torsion_fp[i % 2048] = v
    return np.hstack([rdkit_fp, torsion_fp]).reshape(1, -1)

def create_3d_molecule(mol):
    try:
        mol_3d = Chem.Mol(mol)
        AllChem.EmbedMolecule(mol_3d, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol_3d)
        
        conf = mol_3d.GetConformer()
        
        atoms_x = []
        atoms_y = []
        atoms_z = []
        atom_symbols = []
        atom_colors = []
        
        color_map = {
            'C': 'gray',
            'N': 'blue',
            'O': 'red',
            'F': 'green',
            'Cl': 'green',
            'Br': 'brown',
            'I': 'purple',
            'S': 'yellow',
            'P': 'orange'
        }
        
        for atom in mol_3d.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            atoms_x.append(pos.x)
            atoms_y.append(pos.y)
            atoms_z.append(pos.z)
            symbol = atom.GetSymbol()
            atom_symbols.append(symbol)
            atom_colors.append(color_map.get(symbol, 'pink'))
        
        bonds_x = []
        bonds_y = []
        bonds_z = []
        
        for bond in mol_3d.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            
            bonds_x.extend([atoms_x[i], atoms_x[j], None])
            bonds_y.extend([atoms_y[i], atoms_y[j], None])
            bonds_z.extend([atoms_z[i], atoms_z[j], None])
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter3d(
            x=bonds_x,
            y=bonds_y,
            z=bonds_z,
            mode='lines',
            line=dict(color='gray', width=4),
            hoverinfo='none',
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter3d(
            x=atoms_x,
            y=atoms_y,
            z=atoms_z,
            mode='markers+text',
            marker=dict(
                size=10,
                color=atom_colors,
                line=dict(color='black', width=1)
            ),
            text=atom_symbols,
            textposition='middle center',
            textfont=dict(size=10, color='white'),
            hovertemplate='<b>%{text}</b><br>X: %{x:.2f}<br>Y: %{y:.2f}<br>Z: %{z:.2f}<extra></extra>',
            showlegend=False
        ))
        
        fig.update_layout(
            scene=dict(
                xaxis=dict(showbackground=False, showticklabels=False, title=''),
                yaxis=dict(showbackground=False, showticklabels=False, title=''),
                zaxis=dict(showbackground=False, showticklabels=False, title=''),
                bgcolor='rgba(240, 240, 240, 0.9)'
            ),
            margin=dict(l=0, r=0, t=0, b=0),
            height=450,
            showlegend=False
        )
        
        return fig
    except Exception as e:
        st.warning(f"3D visualization failed: {e}")
        return None


st.set_page_config(page_title="CardioTox Optimizer", layout="wide")
st.title("Cardiotoxicity Prediction & Molecule Optimizer")

with st.sidebar:
    st.header("Molecule Input")
    smiles_input = st.text_input("Enter SMILES:", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C")
    molecule_smiles = st_ketcher(smiles_input, height=400)

col1, col2 = st.columns([1, 1])

raw_mol = Chem.MolFromSmiles(molecule_smiles)
mol = standardize_input(molecule_smiles) if raw_mol else None

if mol:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)

with col1:
    st.subheader("Molecule Visualization")
    if mol:
        viz_tab1, viz_tab2 = st.tabs(["2D Structure", "3D Interactive"])
        
        with viz_tab1:
            st.image(Draw.MolToImage(mol, size=(400, 400)))
        
        with viz_tab2:
            fig_3d = create_3d_molecule(mol)
            if fig_3d:
                st.plotly_chart(fig_3d, use_container_width=True)
                st.caption("Drag to rotate, scroll to zoom, double-click to reset")
            else:
                st.image(Draw.MolToImage(mol, size=(400, 400)))
        
        clean_smiles = Chem.MolToSmiles(mol, canonical=True)
    elif raw_mol:
        st.error("Standardization failed for this molecule.")
    else:
        st.error("Invalid SMILES format.")

with col2:
    st.subheader("XGBoost Model Prediction")
    if mol and assets_loaded:
        features = get_combined_features(mol)
        prediction_score = model.predict_proba(features)[0][1]
        
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction_score * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Cardiotoxicity Risk", 'font': {'size': 24}},
            number={'suffix': "%", 'font': {'size': 48}},
            gauge={
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "darkred" if prediction_score > 0.7 else "orange" if prediction_score > 0.3 else "green"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 30], 'color': '#e8f5e9'},
                    {'range': [30, 70], 'color': '#fff3e0'},
                    {'range': [70, 100], 'color': '#ffebee'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        
        fig_gauge.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=50, b=20),
            font={'color': "darkblue", 'family': "Arial"}
        )
        
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        if prediction_score > 0.7:
            st.error(f"High Cardiotoxicity Risk: {prediction_score:.2%}")
            
            with st.expander("Why might this molecule be toxic?", expanded=True):
                st.write("The model revealed structural features that correlate with cardiotoxicity:")
    
                if logp > 4.5:
                    st.info(f"High lipophilicity:** LogP ({logp:.2f}) > 4.5 often contributes to blocking hERG channels.")
                if mw > 500:
                    st.info(f"Large molecular weight:** MolWeight ({mw:.1f}) > 500 may have non-specific affinity for ion channels.")
    
                st.write("---")
                st.write("Structural Alert Analysis:")
    
                alerts = []
    
                tertiary_amines = mol.GetSubstructMatches(Chem.MolFromSmarts('[N;X3;v3]([C])([C])[C]'))
                if tertiary_amines:
                    alerts.append(("Tertiary amine groups", len(tertiary_amines), "Known hERG channel blockers"))
    
                aromatic_rings = Chem.rdMolDescriptors.CalcNumAromaticRings(mol)
                if aromatic_rings >= 2:
                    alerts.append(("Multiple aromatic rings", aromatic_rings, "Increase membrane permeability and protein binding"))
    
                basic_nitrogens = mol.GetSubstructMatches(Chem.MolFromSmarts('[NH2,NH1,NH0;+0]'))
                if basic_nitrogens:
                    alerts.append(("Basic nitrogen atoms", len(basic_nitrogens), "Can be protonated at physiological pH"))
    
                halogens = mol.GetSubstructMatches(Chem.MolFromSmarts('[F,Cl,Br,I]'))
                if len(halogens) > 2:
                    alerts.append(("Multiple halogen atoms", len(halogens), "Increase lipophilicity and potential toxicity"))
    
                if alerts:
                    for alert_name, count, description in alerts:
                        st.warning(f"{alert_name} ({count}): {description}")
                else:
                    st.info("No obvious structural alerts found, but machine learning model detected subtle patterns.")
    
                st.write("---")
                st.write("Toxicity Hotspot Visualization:")
    
                try:
                    from rdkit.Chem.Draw import rdMolDraw2D
                    import io
        
                    atom_weights = []
                    for atom in mol.GetAtoms():
                        weight = 0.0
            
                        if atom.GetSymbol() == 'N':
                            weight += 0.6
                            if atom.GetTotalDegree() == 3:
                                weight += 0.3
            
                        if atom.GetIsAromatic():
                            weight += 0.4
            
                        if atom.GetSymbol() in ['F', 'Cl', 'Br', 'I']:
                            weight += 0.5
            
                        if atom.GetSymbol() == 'C' and atom.GetTotalDegree() >= 4:
                            weight += 0.2
            
                        atom_weights.append(weight)
        
                    max_weight = max(atom_weights) if atom_weights else 1
                    if max_weight > 0:
                        atom_weights = [w / max_weight for w in atom_weights]
        
                    fig_mol = SimilarityMaps.GetSimilarityMapFromWeights(
                        mol,
                        atom_weights,
                        colorMap='bwr',  
                        contourLines=10,
                        size=(500, 500)
                    )
        
                    st.pyplot(fig_mol, use_container_width=True)
                    st.caption("🔴 Red zones = Higher toxicity contribution | 🔵 Blue zones = Lower risk")
        
                except Exception as e:
                    st.write("Showing molecule with highlighted risk atoms:")
        
                    highlight_atoms = []
                    for idx, atom in enumerate(mol.GetAtoms()):
                        if atom.GetSymbol() in ['N', 'F', 'Cl', 'Br', 'I'] or atom.GetIsAromatic():
                            highlight_atoms.append(idx)
        
                    if highlight_atoms:
                        drawer = rdMolDraw2D.MolDraw2DCairo(500, 500)
                        drawer.DrawMolecule(
                            mol,
                            highlightAtoms=highlight_atoms,
                            highlightAtomColors={idx: (1, 0.3, 0.3) for idx in highlight_atoms}
                        )
                        drawer.FinishDrawing()
                        img = drawer.GetDrawingText()
                        st.image(img)
                        st.caption(f"Highlighted {len(highlight_atoms)} potentially risky atoms")

        elif prediction_score > 0.3:
            st.warning(f"Moderate Risk: {prediction_score:.2%}")
        else:
            st.success(f"Safe / Low Risk: {prediction_score:.2%}")
    else:
        st.info("Input a molecule to see the prediction.")

st.divider()
if mol:
    st.subheader("Lipinski Rule of 5 Analysis")
    
    violations = []
    if mw > 500: violations.append(f"Mass ({mw:.1f} > 500)")
    if logp > 5: violations.append(f"LogP ({logp:.1f} > 5)")
    if hbd > 5: violations.append(f"H-Bond Donors ({hbd} > 5)")
    if hba > 10: violations.append(f"H-Bond Acceptors ({hba} > 10)")
    
    cols = st.columns(4)
    def display_metric(label, value, limit, col):
        is_safe = value <= limit
        color = "green" if is_safe else "red"
        symbol = "✅" if is_safe else "❌"
        col.markdown(f"**{label}**")
        col.markdown(f"<h2 style='color: {color};'>{value:.2f}</h2>", unsafe_allow_html=True)
        col.caption(f"Limit: ≤{limit} {symbol}")

    display_metric("MolWeight", mw, 500, cols[0])
    display_metric("LogP", logp, 5, cols[1])
    display_metric("H-Bond Donors", hbd, 5, cols[2])
    display_metric("H-Bond Acceptors", hba, 10, cols[3])

    if len(violations) <= 1:
        st.success(f"Passed: {len(violations)} violations. The molecule has good oral bioavailability.")
    else:
        st.warning(f"Warning: {len(violations)} violations of Lipinski's rules: {', '.join(violations)}")


st.divider()
st.subheader("Interactive Chemical Space Exploration (UMAP)")

if assets_loaded and mol:
    try:
        features = get_combined_features(mol)
        features_scaled = umap_scaler.transform(features)
        user_coords = reducer.transform(features_scaled)
        
        zoom_level = st.slider("Zoom Level", min_value=10, max_value=50, value=25, step=5,
                              help="Adjust the view around your molecule")
        
        show_density = st.checkbox("Show density contours", value=False)
        
        fig = go.Figure()
        
        safe_color = '#00CC66'  
        toxic_color = '#FF3366'  
        
        safe_mask = bg_labels == 0
        toxic_mask = bg_labels == 1
        
        fig.add_trace(go.Scattergl(
            x=bg_coords[safe_mask, 0],
            y=bg_coords[safe_mask, 1],
            mode='markers',
            marker=dict(
                size=6,
                color=safe_color,
                opacity=0.5,
                line=dict(width=0.5, color='white')
            ),
            name="Safe Compounds",
            hovertemplate="<b>Safe Compound</b><br>UMAP-1: %{x:.2f}<br>UMAP-2: %{y:.2f}<extra></extra>"
        ))
        
        fig.add_trace(go.Scattergl(
            x=bg_coords[toxic_mask, 0],
            y=bg_coords[toxic_mask, 1],
            mode='markers',
            marker=dict(
                size=6,
                color=toxic_color,
                opacity=0.5,
                line=dict(width=0.5, color='white')
            ),
            name="Toxic Compounds",
            hovertemplate="<b>Toxic Compound</b><br>UMAP-1: %{x:.2f}<br>UMAP-2: %{y:.2f}<extra></extra>"
        ))
        
        if show_density:
            from scipy.stats import gaussian_kde
            
            if np.sum(safe_mask) > 10:
                safe_coords = bg_coords[safe_mask]
                kde_safe = gaussian_kde(safe_coords.T)
                x_range = np.linspace(user_coords[0, 0]-zoom_level, user_coords[0, 0]+zoom_level, 50)
                y_range = np.linspace(user_coords[0, 1]-zoom_level, user_coords[0, 1]+zoom_level, 50)
                xx, yy = np.meshgrid(x_range, y_range)
                density_safe = kde_safe(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
                
                fig.add_trace(go.Contour(
                    x=x_range,
                    y=y_range,
                    z=density_safe,
                    showscale=False,
                    contours=dict(
                        coloring='lines',
                        showlabels=False
                    ),
                    line=dict(width=1, color=safe_color),
                    opacity=0.3,
                    name="Safe Density",
                    hoverinfo='skip'
                ))
            
            if np.sum(toxic_mask) > 10:
                toxic_coords = bg_coords[toxic_mask]
                kde_toxic = gaussian_kde(toxic_coords.T)
                density_toxic = kde_toxic(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
                
                fig.add_trace(go.Contour(
                    x=x_range,
                    y=y_range,
                    z=density_toxic,
                    showscale=False,
                    contours=dict(
                        coloring='lines',
                        showlabels=False
                    ),
                    line=dict(width=1, color=toxic_color),
                    opacity=0.3,
                    name="Toxic Density",
                    hoverinfo='skip'
                ))
        
        fig.add_trace(go.Scatter(
            x=[user_coords[0, 0]],
            y=[user_coords[0, 1]],
            mode='markers',
            marker=dict(
                color='#FFD700',
                size=20,
                symbol='star',
                line=dict(width=3, color='#FF8C00'),
            ),
            name="Your Molecule",
            hovertemplate="<b>Your Target Molecule</b><br>UMAP-1: %{x:.2f}<br>UMAP-2: %{y:.2f}<extra></extra>"
        ))
        
        fig.add_annotation(
            x=user_coords[0, 0],
            y=user_coords[0, 1],
            text="<b>Target Molecule</b>",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.5,
            arrowwidth=2.5,
            arrowcolor="#FF8C00",
            ax=0,
            ay=-45,
            font=dict(size=14, color="white", family="Arial Black"),
            bgcolor="rgba(255, 140, 0, 0.9)",
            bordercolor="#FFD700",
            borderwidth=2,
            borderpad=6
        )
        
        x_center, y_center = user_coords[0, 0], user_coords[0, 1]
        distances = np.sqrt((bg_coords[:, 0] - x_center)**2 + (bg_coords[:, 1] - y_center)**2)
        nearest_indices = np.argsort(distances)[:20]
        nearest_toxic_ratio = np.mean(bg_labels[nearest_indices])
        
        fig.update_layout(
            template="plotly_white",
            height=700,
            xaxis=dict(
                title="<b>UMAP Feature 1</b>",
                range=[x_center-zoom_level, x_center+zoom_level],
                gridcolor='#e0e0e0',
                showgrid=True,
                zeroline=True,
                zerolinewidth=2,
                zerolinecolor='#bdbdbd'
            ),
            yaxis=dict(
                title="<b>UMAP Feature 2</b>",
                range=[y_center-zoom_level, y_center+zoom_level],
                gridcolor='#e0e0e0',
                showgrid=True,
                zeroline=True,
                zerolinewidth=2,
                zerolinecolor='#bdbdbd'
            ),
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.98,
                xanchor="right",
                x=0.98,
                bgcolor="rgba(255, 255, 255, 0.9)",
                bordercolor="#333",
                borderwidth=1,
                font=dict(size=12)
            ),
            margin=dict(l=60, r=60, t=80, b=60),
            plot_bgcolor='#fafafa',
            hovermode='closest'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.caption("**Tip:** Use the zoom slider above to adjust the view. The plot shows similar compounds in chemical space - molecules closer together have similar structures.")
        
        

    except Exception as e:
        st.error(f"Error in UMAP projection: {e}")
        st.exception(e)