"""
Book Recommendation System - Interactive Demo
A comprehensive Streamlit demo showcasing all recommendation models
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from streamlit_option_menu import option_menu
import sys
import os

# Configure page
st.set_page_config(
    page_title="Book Recommendation System Demo",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add custom CSS for professional UI
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #2c3e50;
    }
    
    /* Main content area */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        background-color: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        margin-top: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
    }
    
    /* Headers */
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        color: #ffffff;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 8px rgba(0,0,0,0.3);
        background: rgba(0, 0, 0, 0.1);
        padding: 2rem;
        border-radius: 20px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Sidebar Styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%) !important;
    }
    
    .css-1d391kg .stSelectbox label,
    .css-1d391kg .stButton label,
    .css-1d391kg h1, .css-1d391kg h2, .css-1d391kg h3,
    .css-1d391kg p, .css-1d391kg span,
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] div {
        color: white !important;
    }
    
    /* Force navigation menu text to be white */
    [data-testid="stSidebar"] .nav-link,
    [data-testid="stSidebar"] .nav-link span,
    [data-testid="stSidebar"] button,
    [data-testid="stSidebar"] button span,
    [data-testid="stSidebar"] .nav-link-selected,
    [data-testid="stSidebar"] .nav-link-selected span,
    .css-1d391kg .nav-link,
    .css-1d391kg .nav-link span,
    .css-1d391kg button span,
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
        font-weight: 500 !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.5) !important;
    }
    
    /* Option menu custom styling */
    .nav-link {
        background-color: transparent !important;
        color: white !important;
        border-radius: 10px !important;
        margin: 5px 0 !important;
        padding: 12px 16px !important;
        font-weight: 500 !important;
        transition: all 0.3s ease !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
    
    .nav-link:hover {
        background-color: rgba(255, 255, 255, 0.1) !important;
        transform: translateX(5px) !important;
        border-color: rgba(255, 255, 255, 0.3) !important;
    }
    
    .nav-link-selected {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2) !important;
        transform: translateX(5px) !important;
    }
    
    /* Model Cards */
    .model-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        border-left: 5px solid;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        border: 1px solid rgba(0,0,0,0.05);
    }
    
    .model-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(0,0,0,0.15);
    }
    
    /* Metrics */
    .metric-big {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Success Cards */
    .success-card {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 50%);
        border: 1px solid #28a745;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 5px 15px rgba(40, 167, 69, 0.2);
        color: #155724;
        font-weight: 500;
    }
    
    /* Book Cards */
    .book-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
        margin: 1rem 0.5rem;
        border: 1px solid rgba(0,0,0,0.05);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .book-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(0,0,0,0.15);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
        background: linear-gradient(135deg, #5a67d8 0%, #6b46c1 100%);
    }
    
    /* Selectbox */
    .stSelectbox > div > div {
        background-color: white;
        border: 2px solid #e2e8f0;
        border-radius: 10px;
        color: #2d3748;
    }
    
    /* Text contrast fixes */
    .stMarkdown p, .stMarkdown span, .stMarkdown div {
        color: #2c3e50 !important;
    }
    
    /* Metric styling */
    [data-testid="metric-container"] {
        background: white;
        border: 1px solid rgba(0,0,0,0.05);
        padding: 1rem;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        transition: transform 0.3s ease;
    }
    
    [data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.12);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(255,255,255,0.1);
        border-radius: 15px;
        padding: 5px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 10px;
        color: #2c3e50;
        font-weight: 500;
        padding: 10px 20px;
        transition: all 0.3s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
    }
    
    /* Progress bars */
    .stProgress > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: rgba(255,255,255,0.9);
        border-radius: 10px;
        color: #2c3e50 !important;
        font-weight: 600;
    }
    
    /* Alert boxes */
    .stAlert {
        border-radius: 15px;
        border: none;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
    
    /* Data frame styling */
    .stDataFrame {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
    
    /* Sidebar divider */
    hr {
        border-color: rgba(255,255,255,0.2) !important;
        margin: 1.5rem 0 !important;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #5a67d8 0%, #6b46c1 100%);
    }
    
    /* Glass morphism cards with hover effects */
    .glass-card {
        background: rgba(255, 255, 255, 0.15) !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 20px !important;
        padding: 1.5rem !important;
        text-align: center !important;
        margin: 0.5rem !important;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1) !important;
        transition: all 0.3s ease !important;
        cursor: pointer !important;
    }
    
    .glass-card:hover {
        transform: translateY(-5px) scale(1.02) !important;
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.2) !important;
        background: rgba(255, 255, 255, 0.2) !important;
        border-color: rgba(255, 255, 255, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

# Import components
try:
    from components.model_manager import ModelManager
    from components.data_loader import DataLoader
except ImportError as e:
    st.error(f"Failed to import components: {e}")
    st.stop()

# Helper function for color transparency
def hex_to_rgba(hex_color, alpha=0.5):
    """Convert hex color to rgba format with transparency"""
    hex_color = hex_color.lstrip('#')
    rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return f'rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {alpha})'

# Consistent model colors for all charts
MODEL_COLORS = {
    'SVD': '#4682B4',
    'Hybrid': '#228B22', 
    'Baseline': '#FF8C00',
    'Content': '#8A2BE2',
    'NMF': '#9932CC',
    'Item-CF': '#DC143C'
}

# Initialize session state
if 'model_manager' not in st.session_state:
    st.session_state.model_manager = ModelManager()
if 'data_loader' not in st.session_state:
    st.session_state.data_loader = DataLoader()

# Sidebar Navigation
with st.sidebar:
    # Logo and title with better styling
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image("https://cdn-icons-png.flaticon.com/512/3330/3330395.png", width=60)
    with col2:
        st.markdown("""
        <div style='padding-top: 10px;'>
            <h2 style='color: white; margin: 0; font-weight: 600; font-size: 1.4rem;'>📚 Book RecSys</h2>
            <p style='color: rgba(255,255,255,0.7); margin: 0; font-size: 0.9rem;'>ML-Powered Demo</p>
        </div>
        """, unsafe_allow_html=True)
    
    selected = option_menu(
        menu_title=None,
        options=["🏠 Home", "🎮 Playground", "📊 Visual Testing", "👤 New User", "📈 Analytics", "🔍 Explainable"],
        icons=["house", "controller", "bar-chart", "person-plus", "graph-up", "search"],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {
                "padding": "0!important", 
                "background-color": "transparent",
                "border": "none"
            },
            "icon": {
                "color": "#ffffff", 
                "font-size": "18px",
                "margin-right": "10px"
            },
            "nav-link": {
                "font-size": "16px", 
                "text-align": "left", 
                "margin": "5px 0px",
                "padding": "12px 16px",
                "border-radius": "10px",
                "color": "#ffffff !important",
                "background-color": "transparent",
                "border": "1px solid rgba(255, 255, 255, 0.1)",
                "transition": "all 0.3s ease",
                "--hover-color": "rgba(255, 255, 255, 0.1)",
                "font-weight": "500"
            },
            "nav-link-selected": {
                "background": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
                "color": "#ffffff",
                "box-shadow": "0 4px 15px rgba(0, 0, 0, 0.2)",
                "transform": "translateX(5px)",
                "border": "1px solid rgba(255, 255, 255, 0.3)"
            },
        }
    )
    
    # System Status
    st.divider()
    st.markdown("<h3 style='color: white; margin-bottom: 1rem;'>🔧 System Status</h3>", unsafe_allow_html=True)
    
    if st.session_state.model_manager.is_loaded:
        st.markdown("""
        <div style='background: rgba(40, 167, 69, 0.2); border: 1px solid #28a745; 
                    border-radius: 10px; padding: 1rem; margin: 0.5rem 0; color: white;'>
            ✅ <strong>Models Loaded Successfully</strong>
        </div>
        """, unsafe_allow_html=True)
        
        # Show model status
        models = st.session_state.model_manager.get_all_models()
        for name, model in models.items():
            status = "✅" if model is not None else "❌"
            color = "#28a745" if model is not None else "#dc3545"
            bg_color = "rgba(40, 167, 69, 0.1)" if model is not None else "rgba(220, 53, 69, 0.1)"
            st.markdown(f"""
            <div style='background: {bg_color}; border-radius: 8px; padding: 0.5rem; 
                        margin: 0.3rem 0; color: white; font-size: 0.9rem;'>
                <span style='color: {color}; font-weight: 600;'>{status}</span> {name}
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background: rgba(255, 193, 7, 0.2); border: 1px solid #ffc107; 
                    border-radius: 10px; padding: 1rem; margin: 0.5rem 0; color: white;'>
            ⚠️ <strong>Models Not Loaded</strong>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 Initialize Models", key="init_models"):
            st.session_state.model_manager.initialize()
            st.experimental_rerun()

# Main Content
if selected == "🏠 Home":
    st.markdown("<h1 class='main-header'>📚 Book Recommendation System</h1>", unsafe_allow_html=True)
    st.markdown("""
    <p style='text-align: center; font-size: 1.2rem; color: #ffffff; 
              text-shadow: 1px 1px 4px rgba(0,0,0,0.5); 
              background: rgba(0, 0, 0, 0.05);
              padding: 1rem; border-radius: 15px; 
              backdrop-filter: blur(5px);
              margin-bottom: 2rem;'>
        Advanced ML-powered book recommendations with explainable AI
    </p>
    """, unsafe_allow_html=True)
    
    # Performance Overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div style='background: rgba(255, 255, 255, 0.15); 
                    backdrop-filter: blur(10px); 
                    border: 1px solid rgba(255, 255, 255, 0.2);
                    border-radius: 20px; padding: 1.5rem; 
                    text-align: center; margin: 0.5rem;
                    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
                    transition: transform 0.3s ease;'>
            <div style='font-size: 2rem; margin-bottom: 0.5rem;'>🏆</div>
            <div style='color: #ffffff; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;'>Best Model</div>
            <div style='color: #ffffff; font-size: 2rem; font-weight: 700; margin-bottom: 0.3rem;'>SVD</div>
            <div style='color: rgba(255, 255, 255, 0.8); font-size: 0.8rem;'>16.5% precision@10</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: rgba(255, 255, 255, 0.15); 
                    backdrop-filter: blur(10px); 
                    border: 1px solid rgba(255, 255, 255, 0.2);
                    border-radius: 20px; padding: 1.5rem; 
                    text-align: center; margin: 0.5rem;
                    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);'>
            <div style='font-size: 2rem; margin-bottom: 0.5rem;'>🎯</div>
            <div style='color: #ffffff; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;'>Hybrid System</div>
            <div style='color: #ffffff; font-size: 2rem; font-weight: 700; margin-bottom: 0.3rem;'>13.5%</div>
            <div style='color: rgba(255, 255, 255, 0.8); font-size: 0.8rem;'>83% improvement</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style='background: rgba(255, 255, 255, 0.15); 
                    backdrop-filter: blur(10px); 
                    border: 1px solid rgba(255, 255, 255, 0.2);
                    border-radius: 20px; padding: 1.5rem; 
                    text-align: center; margin: 0.5rem;
                    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);'>
            <div style='font-size: 2rem; margin-bottom: 0.5rem;'>📊</div>
            <div style='color: #ffffff; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;'>Models Available</div>
            <div style='color: #ffffff; font-size: 2rem; font-weight: 700; margin-bottom: 0.3rem;'>6</div>
            <div style='color: rgba(255, 255, 255, 0.8); font-size: 0.8rem;'>All functional</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div style='background: rgba(255, 255, 255, 0.15); 
                    backdrop-filter: blur(10px); 
                    border: 1px solid rgba(255, 255, 255, 0.2);
                    border-radius: 20px; padding: 1.5rem; 
                    text-align: center; margin: 0.5rem;
                    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);'>
            <div style='font-size: 2rem; margin-bottom: 0.5rem;'>👥</div>
            <div style='color: #ffffff; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;'>Users Tested</div>
            <div style='color: #ffffff; font-size: 2rem; font-weight: 700; margin-bottom: 0.3rem;'>20</div>
            <div style='color: rgba(255, 255, 255, 0.8); font-size: 0.8rem;'>Visual validation</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # System Architecture
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div style='background: rgba(255, 255, 255, 0.1); 
                    backdrop-filter: blur(10px); 
                    border: 1px solid rgba(255, 255, 255, 0.2);
                    border-radius: 15px; padding: 1rem; 
                    margin-bottom: 1rem;'>
            <h3 style='color: #ffffff; margin: 0; font-weight: 600; text-shadow: 1px 1px 4px rgba(0,0,0,0.3);'>
                🏗️ System Architecture
            </h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Model performance chart
        perf_data = st.session_state.data_loader.get_model_performances()
        
        if perf_data:
            models = list(perf_data.keys())
            precisions = [perf_data[model]['precision'] for model in models]
            colors = ['#4682B4', '#228B22', '#FF8C00', '#8A2BE2', '#DC143C'][:len(models)]
            
            fig = go.Figure(data=[
                go.Bar(x=models, y=precisions, marker_color=colors,
                       text=[f"{p:.3f}" for p in precisions],
                       textposition='auto',
                       textfont=dict(color='white', size=12, family="Inter"))
            ])
            fig.update_layout(
                title=dict(
                    text="Model Performance Comparison",
                    font=dict(color='white', size=16, family="Inter"),
                    x=0.5
                ),
                xaxis=dict(
                    title="Model",
                    color='white',
                    gridcolor='rgba(255,255,255,0.2)'
                ),
                yaxis=dict(
                    title="Precision@10",
                    color='white',
                    gridcolor='rgba(255,255,255,0.2)'
                ),
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                height=400,
                font=dict(color='white', family="Inter")
            )
            
            # Container with glass effect
            st.markdown("""
            <div style='background: rgba(255, 255, 255, 0.05); 
                        backdrop-filter: blur(5px); 
                        border: 1px solid rgba(255, 255, 255, 0.1);
                        border-radius: 15px; padding: 1rem; 
                        margin: 1rem 0;'>
            """, unsafe_allow_html=True)
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div style='background: rgba(255, 255, 255, 0.1); 
                    backdrop-filter: blur(10px); 
                    border: 1px solid rgba(255, 255, 255, 0.2);
                    border-radius: 15px; padding: 1rem; 
                    margin-bottom: 1rem;'>
            <h3 style='color: #ffffff; margin: 0; font-weight: 600; text-shadow: 1px 1px 4px rgba(0,0,0,0.3);'>
                📈 Key Insights
            </h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Success metrics
        summary = st.session_state.data_loader.get_performance_summary()
        
        if summary:
            st.markdown(f"""
            <div style='background: rgba(40, 167, 69, 0.15); 
                        border: 1px solid rgba(40, 167, 69, 0.3);
                        border-radius: 15px; padding: 1.5rem; 
                        margin: 1rem 0; color: #ffffff;
                        backdrop-filter: blur(5px);'>
                <h4 style='color: #ffffff; margin-bottom: 1rem;'>🎯 Best Performance</h4>
                <p><strong>{summary.get('best_model', 'SVD')}</strong> model achieved 
                <strong>{summary.get('best_precision', 0.165):.1%}</strong> precision@10</p>
            </div>
            
            <div style='background: rgba(0, 123, 255, 0.15); 
                        border: 1px solid rgba(0, 123, 255, 0.3);
                        border-radius: 15px; padding: 1.5rem; 
                        margin: 1rem 0; color: #ffffff;
                        backdrop-filter: blur(5px);'>
                <h4 style='color: #ffffff; margin-bottom: 1rem;'>📈 Improvement</h4>
                <p><strong>{summary.get('improvement_over_baseline', 83):.0f}%</strong> 
                improvement over baseline recommendations</p>
            </div>
            
            <div style='background: rgba(108, 117, 125, 0.15); 
                        border: 1px solid rgba(108, 117, 125, 0.3);
                        border-radius: 15px; padding: 1.5rem; 
                        margin: 1rem 0; color: #ffffff;
                        backdrop-filter: blur(5px);'>
                <h4 style='color: #ffffff; margin-bottom: 1rem;'>✅ Validation</h4>
                <p>Tested on <strong>{summary.get('users_tested', 20)}</strong> 
                real users with concrete examples</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.divider()
    
    # Available Models
    st.markdown("""
    <div style='background: rgba(255, 255, 255, 0.1); 
                backdrop-filter: blur(10px); 
                border: 1px solid rgba(255, 255, 255, 0.2);
                border-radius: 15px; padding: 1rem; 
                margin: 2rem 0 1rem 0;'>
        <h3 style='color: #ffffff; margin: 0; font-weight: 600; text-shadow: 1px 1px 4px rgba(0,0,0,0.3);'>
            🤖 Available Models
        </h3>
    </div>
    """, unsafe_allow_html=True)
    
    cols = st.columns(3)
    for i, (model_name, info) in enumerate(st.session_state.model_manager.model_info.items()):
        with cols[i % 3]:
            perf = st.session_state.model_manager.get_model_performance(model_name)
            precision = perf.get('precision', 0) * 100
            
            st.markdown(f"""
            <div class='model-card' style='border-color: {info["color"]}'>
                <h4>{info["emoji"]} {info["name"]}</h4>
                <p><strong>Performance:</strong> {precision:.1f}% precision@10</p>
                <p>{info["description"]}</p>
                <p><strong>Pros:</strong> {', '.join(info["pros"][:2])}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # System Statistics
    st.divider()
    st.subheader("📊 Dataset Statistics")
    
    stats = st.session_state.data_loader.get_system_stats()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Users", f"{stats['total_users']:,}")
    with col2:
        st.metric("Total Books", f"{stats['total_books']:,}")
    with col3:
        st.metric("Total Ratings", f"{stats['total_ratings']:,}")
    with col4:
        st.metric("Average Rating", f"{stats['avg_rating']}")

elif selected == "🎮 Playground":
    st.header("🎮 Interactive Model Playground")
    st.markdown("Compare different recommendation models and see how they work for different users.")
    
    # Initialize models if not loaded
    if not st.session_state.model_manager.is_loaded:
        with st.spinner("Initializing models..."):
            st.session_state.model_manager.initialize()
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🎛️ Controls")
        
        # User Selection
        st.markdown("**Select User:**")
        available_users = st.session_state.model_manager.get_available_users(20)
        sample_users = st.session_state.data_loader.get_sample_users()
        
        user_options = ["Custom User"] + [f"User {u['user_id']} - {u['profile']}" for u in sample_users]
        selected_user = st.selectbox("Choose a user:", user_options)
        
        if selected_user == "Custom User":
            user_id = None
            st.markdown("**Rate some books:**")
            
            popular_books = st.session_state.data_loader.load_popular_books(20)
            user_ratings = {}
            
            for i, book in enumerate(popular_books[:5]):
                rating = st.slider(
                    f"{book['title'][:30]}...",
                    min_value=0,
                    max_value=5,
                    value=0,
                    key=f"rating_{i}"
                )
                if rating > 0:
                    user_ratings[book['id']] = rating
            
            user_rated_books = list(user_ratings.keys()) if user_ratings else []
            user_profile = None
            
        else:
            # Extract user ID from selection
            user_id = int(selected_user.split()[1])
            user_profile = st.session_state.model_manager.get_user_profile(user_id)
            user_rated_books = user_profile['rated_books'] if user_profile else []
        
        # Model Selection
        st.markdown("**Select Model:**")
        model_names = list(st.session_state.model_manager.model_info.keys())
        selected_models = st.multiselect(
            "Choose models to compare:",
            model_names,
            default=["SVD", "Hybrid", "Baseline"]
        )
        
        # Number of recommendations
        n_recs = st.slider("Number of recommendations:", 1, 15, 5)
    
    with col2:
        st.subheader("👤 User Profile")
        
        if user_profile:
            col2a, col2b = st.columns(2)
            with col2a:
                st.metric("Books Rated", user_profile['total_ratings'])
                st.metric("Average Rating", f"{user_profile['avg_rating']}/5")
            with col2b:
                st.metric("Rating Std Dev", f"{user_profile['rating_std']:.1f}")
                st.metric("User ID", user_profile['user_id'])
            
            st.markdown("**Favorite Books:**")
            for book in user_profile['favorite_books'][:3]:
                st.markdown(f"• *{book['title']}* by {book['authors']} (rated {book['user_rating']}/5)")
        
        elif user_rated_books:
            st.info(f"Custom user with {len(user_rated_books)} rated books")
        else:
            st.info("Select a user or rate some books to get started")
        
        st.divider()
        st.subheader("🎯 Recommendations")
        
        if selected_models and (user_profile or user_rated_books):
            tabs = st.tabs(selected_models)
            
            for i, model_name in enumerate(selected_models):
                with tabs[i]:
                    model_info = st.session_state.model_manager.get_model_info(model_name)
                    
                    # Model header
                    st.markdown(f"""
                    <div style='background: {model_info['color']}20; padding: 1rem; border-radius: 5px; margin-bottom: 1rem;'>
                        <h4>{model_info['emoji']} {model_info['name']}</h4>
                        <p>{model_info['description']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Get recommendations
                    recommendations = st.session_state.model_manager.get_recommendations(
                        model_name, user_id, user_rated_books, n_recs
                    )
                    
                    if recommendations:
                        for j, book in enumerate(recommendations):
                            with st.container():
                                col_a, col_b = st.columns([1, 3])
                                with col_a:
                                    st.markdown(f"**#{j+1}**")
                                    st.markdown(f"⭐ {book['avg_rating']}/5")
                                with col_b:
                                    st.markdown(f"**{book['title']}**")
                                    st.markdown(f"*by {book['authors']}*")
                                    st.markdown(f"{book['description']}")
                                st.divider()
                    else:
                        st.warning("No recommendations available from this model")

elif selected == "📊 Visual Testing":
    st.header("📊 Visual Testing Results")
    st.markdown("Results from testing 20 random users with concrete examples")
    
    # Performance Summary
    summary = st.session_state.data_loader.get_performance_summary()
    perf_data = st.session_state.data_loader.get_model_performances()
    
    if summary:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🏆 Best Model", summary.get('best_model', 'SVD'))
        with col2:
            st.metric("📈 Best Performance", f"{summary.get('best_precision', 0.165):.1%}")
        with col3:
            st.metric("📊 Improvement", f"{summary.get('improvement_over_baseline', 83):.0f}%")
    
    # Detailed Performance Table
    st.subheader("🎯 Model Performance Comparison")
    
    if perf_data:
        df_data = []
        for model, data in perf_data.items():
            model_info = st.session_state.model_manager.get_model_info(model)
            df_data.append({
                'Model': f"{model_info.get('emoji', '🤖')} {model}",
                'Precision@10': f"{data['precision']:.4f}",
                'Std Dev': f"{data['std']:.4f}",
                'Min': f"{data['min']:.3f}",
                'Max': f"{data['max']:.3f}",
                'Rank': data['rank']
            })
        
        df = pd.DataFrame(df_data).sort_values('Rank')
        st.dataframe(df, use_container_width=True, hide_index=True)
    
    # Success Stories
    st.subheader("🌟 Success Stories")
    success_stories = st.session_state.data_loader.get_success_stories()
    
    if success_stories:
        for story in success_stories:
            with st.expander(f"User {story['user_id']} - {story['profile']}"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Favorite Books:**")
                    for book in story['favorite_books']:
                        st.markdown(f"• {book}")
                with col2:
                    st.markdown("**SVD Recommendations:**")
                    for book in story['recommended_books']:
                        st.markdown(f"• {book}")
                
                st.success(f"**Result:** {story['svd_performance']:.1%} precision - {story['explanation']}")
    
    # Detailed Examples
    st.subheader("📝 Detailed User Examples")
    examples = st.session_state.data_loader.get_detailed_examples()
    
    if examples:
        for example in examples:
            with st.expander(f"User {example['user_id']} - {example['books_rated']} books rated"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**Profile:** {example['avg_rating']:.1f} average rating")
                    st.markdown(f"**Test Books Liked:** {example['test_relevant']}")
                
                with col2:
                    st.markdown("**Model Performance:**")
                    for model, data in example['models'].items():
                        precision = data['precision']
                        hits = data['hits']
                        color = "green" if precision > 0.1 else "orange" if precision > 0 else "red"
                        st.markdown(f"<span style='color: {color}'>• {model}: {precision:.3f} ({hits}/10 hits)</span>", 
                                  unsafe_allow_html=True)

elif selected == "👤 New User":
    st.header("👤 New User Simulation")
    st.markdown("Experience how our system handles new users with limited or no rating history")
    
    # Cold Start Demo
    st.subheader("🆕 Cold Start Experience")
    st.markdown("Rate a few books below and see how recommendations evolve:")
    
    # Initialize session state for ratings
    if 'new_user_ratings' not in st.session_state:
        st.session_state.new_user_ratings = {}
    
    popular_books = st.session_state.data_loader.load_popular_books(15)
    
    # Rating interface
    st.markdown("**Step 1: Rate some books (0 = haven't read, 1-5 = rating)**")
    
    cols = st.columns(3)
    for i, book in enumerate(popular_books):
        with cols[i % 3]:
            rating = st.selectbox(
                f"{book['title'][:25]}...",
                options=[0, 1, 2, 3, 4, 5],
                index=0,
                key=f"new_user_rating_{book['id']}"
            )
            st.caption(f"by {book['authors'][:30]}...")
            st.caption(f"⭐ {book['avg_rating']}/5 ({book['rating_count']:,} ratings)")
            
            if rating > 0:
                st.session_state.new_user_ratings[book['id']] = rating
    
    # Show recommendations based on current ratings
    if st.session_state.new_user_ratings:
        st.markdown("**Step 2: Your personalized recommendations:**")
        
        rated_books = list(st.session_state.new_user_ratings.keys())
        
        # Compare different models for cold start
        models_to_test = ['Content', 'Hybrid', 'Baseline']
        tabs = st.tabs(models_to_test)
        
        for i, model_name in enumerate(models_to_test):
            with tabs[i]:
                model_info = st.session_state.model_manager.get_model_info(model_name)
                
                st.markdown(f"""
                <div style='background: {model_info['color']}20; padding: 0.5rem; border-radius: 5px; margin-bottom: 1rem;'>
                    <h5>{model_info['emoji']} {model_info['name']}</h5>
                    <p style='margin: 0;'><small>{model_info['description']}</small></p>
                </div>
                """, unsafe_allow_html=True)
                
                recommendations = st.session_state.model_manager.get_recommendations(
                    model_name, None, rated_books, 8
                )
                
                if recommendations:
                    cols_rec = st.columns(2)
                    for j, book in enumerate(recommendations):
                        with cols_rec[j % 2]:
                            st.markdown(f"""
                            <div class='book-card'>
                                <h6>{book['title']}</h6>
                                <p><em>by {book['authors']}</em></p>
                                <p>⭐ {book['avg_rating']}/5 from {book['rating_count']:,} readers</p>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.warning("No recommendations available from this model")
        
        # Show rating summary
        st.markdown("**Your Current Ratings:**")
        rating_summary = []
        for book_id, rating in st.session_state.new_user_ratings.items():
            book_info = st.session_state.model_manager.get_book_info(book_id)
            if book_info:
                rating_summary.append(f"• *{book_info['title']}* - {rating}/5")
        
        for summary in rating_summary[:5]:
            st.markdown(summary)
    
    else:
        st.info("👆 Rate some books above to see personalized recommendations!")
    
    # Reset button
    if st.button("🔄 Reset Ratings"):
        st.session_state.new_user_ratings = {}
        st.experimental_rerun()

elif selected == "📈 Analytics":
    st.header("📈 Performance Analytics")
    st.markdown("Deep dive into model performance metrics and comparisons")
    
    # Performance data
    perf_data = st.session_state.data_loader.get_model_performances()
    
    if perf_data:
        # Precision comparison chart
        st.subheader("🎯 Precision@10 Comparison")
        
        models = list(perf_data.keys())
        precisions = [perf_data[model]['precision'] for model in models]
        # Use consistent colors
        colors = [MODEL_COLORS.get(model, '#1f77b4') for model in models]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=models,
            y=precisions,
            marker_color=colors,
            text=[f"{p:.3f}" for p in precisions],
            textposition='auto'
        ))
        fig.update_layout(
            title="Model Precision@10 Performance",
            xaxis_title="Model",
            yaxis_title="Precision@10",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Performance distribution
        st.subheader("📊 Performance Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Standard deviation comparison
            stds = [perf_data[model]['std'] for model in models]
            
            fig_std = go.Figure()
            fig_std.add_trace(go.Bar(
                x=models,
                y=stds,
                marker_color=colors,
                text=[f"{s:.3f}" for s in stds],
                textposition='auto'
            ))
            fig_std.update_layout(
                title="Performance Consistency (Lower = Better)",
                xaxis_title="Model",
                yaxis_title="Standard Deviation",
                height=400
            )
            st.plotly_chart(fig_std, use_container_width=True)
        
        with col2:
            # Min-Max range
            mins = [perf_data[model]['min'] for model in models]
            maxs = [perf_data[model]['max'] for model in models]
            
            fig_range = go.Figure()
            # Convert hex colors to rgba for transparency using helper function
            rgba_colors = [hex_to_rgba(c, 0.5) for c in colors]
            
            fig_range.add_trace(go.Bar(
                name='Min Performance',
                x=models,
                y=mins,
                marker_color=rgba_colors  # Semi-transparent
            ))
            fig_range.add_trace(go.Bar(
                name='Max Performance',
                x=models,
                y=maxs,
                marker_color=colors
            ))
            fig_range.update_layout(
                title="Performance Range (Min-Max)",
                xaxis_title="Model",
                yaxis_title="Precision@10",
                height=400,
                barmode='overlay'
            )
            st.plotly_chart(fig_range, use_container_width=True)
    
    # Model Recommendations
    st.subheader("💡 Production Recommendations")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class='success-card'>
        <h4>🚀 Primary Deployment</h4>
        <p><strong>SVD Model</strong></p>
        <p>• Best overall performance (16.5%)</p>
        <p>• Handles diverse users well</p>
        <p>• Recommended for 60% of traffic</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class='success-card'>
        <h4>🎯 Backup System</h4>
        <p><strong>Hybrid Model</strong></p>
        <p>• Consistent performance (13.5%)</p>
        <p>• Good fallback mechanism</p>
        <p>• Recommended for 30% of traffic</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class='success-card'>
        <h4>🆕 Cold Start</h4>
        <p><strong>Content-Based</strong></p>
        <p>• Best for new users</p>
        <p>• No historical data needed</p>
        <p>• Recommended for onboarding</p>
        </div>
        """, unsafe_allow_html=True)

elif selected == "🔍 Explainable":
    st.header("🔍 Explainable AI")
    st.markdown("Understand how each recommendation model works and makes decisions")
    
    # Model explanations
    st.subheader("🤖 How Each Model Works")
    
    for model_name, info in st.session_state.model_manager.model_info.items():
        with st.expander(f"{info['emoji']} {info['name']}"):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown(f"**Description:** {info['description']}")
                
                # Model-specific explanations
                if model_name == 'Baseline':
                    st.markdown("""
                    **How it works:**
                    1. Calculate popularity score for each book
                    2. Weight by average rating (60%) and popularity (40%)
                    3. Recommend top books to all users
                    
                    **Best for:** New users, fallback recommendations
                    """)
                elif model_name == 'SVD':
                    st.markdown("""
                    **How it works:**
                    1. Create user-item rating matrix
                    2. Apply Singular Value Decomposition
                    3. Extract latent factors (topics/preferences)
                    4. Predict ratings using learned factors
                    
                    **Best for:** Users with diverse preferences
                    """)
                elif model_name == 'Content':
                    st.markdown("""
                    **How it works:**
                    1. Process book metadata (genres, authors, descriptions)
                    2. Create TF-IDF content vectors
                    3. Calculate content similarity between books
                    4. Recommend similar books to user's favorites
                    
                    **Best for:** Genre-specific users, cold start
                    """)
                elif model_name == 'Hybrid':
                    st.markdown("""
                    **How it works:**
                    1. Get recommendations from all base models
                    2. Apply weighted voting (SVD: 30%, Content: 30%, etc.)
                    3. Combine and rank final recommendations
                    4. Provide fallback if individual models fail
                    
                    **Best for:** Balanced, consistent performance
                    """)
            
            with col2:
                # Performance metrics
                perf = st.session_state.model_manager.get_model_performance(model_name)
                if perf:
                    st.metric("Precision@10", f"{perf['precision']:.3f}")
                    st.metric("Rank", f"#{perf['rank']}")
                
                st.markdown("**Pros:**")
                for pro in info['pros']:
                    st.markdown(f"• {pro}")
                
                st.markdown("**Cons:**")
                for con in info['cons']:
                    st.markdown(f"• {con}")
    
    # Transparency Tools
    st.subheader("🔍 Recommendation Transparency")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Model Confidence Indicators:**
        - **High Confidence**: User has many ratings, clear preferences
        - **Medium Confidence**: Some ratings, mixed preferences  
        - **Low Confidence**: Few ratings, uncertain preferences
        """)
        
        # Example confidence visualization
        confidence_data = {
            'Model': ['SVD', 'Hybrid', 'Content', 'Baseline'],
            'Confidence': [0.85, 0.78, 0.65, 0.45]
        }
        fig_conf = px.bar(confidence_data, x='Model', y='Confidence',
                         title="Model Confidence Example",
                         color='Confidence', color_continuous_scale='RdYlGn')
        st.plotly_chart(fig_conf, use_container_width=True)
    
    with col2:
        st.markdown("""
        **Bias Detection:**
        - **Popularity Bias**: Tendency to recommend popular books
        - **Genre Bias**: Over-specialization in user's preferred genres
        - **Diversity Score**: Variety in recommendations
        """)
        
        # Example bias metrics
        bias_data = pd.DataFrame({
            'Metric': ['Popularity Bias', 'Genre Diversity', 'Author Diversity'],
            'Baseline': [0.9, 0.2, 0.3],
            'SVD': [0.4, 0.7, 0.6],
            'Content': [0.3, 0.9, 0.4]
        })
        
        fig_bias = go.Figure()
        for model in ['Baseline', 'SVD', 'Content']:
            fig_bias.add_trace(go.Scatter(
                x=bias_data['Metric'],
                y=bias_data[model],
                mode='lines+markers',
                name=model
            ))
        
        fig_bias.update_layout(
            title="Bias Analysis Example",
            yaxis_title="Score (0-1)",
            height=400
        )
        st.plotly_chart(fig_bias, use_container_width=True)

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    📚 Book Recommendation System Demo | Built with Streamlit | 
    Powered by Advanced ML Algorithms
</div>
""", unsafe_allow_html=True)

if __name__ == "__main__":
    pass