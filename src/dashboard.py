import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from dash import Dash, dcc, html, Input, Output
import plotly.graph_objects as go

# Load data
full_data = pd.read_csv('../data/processed/full_data.csv',
                        index_col='datetime', parse_dates=True)

model_results = pd.read_csv('../data/processed/model_comparison.csv')

sensor_cols = ['Accelerometer1RMS', 'Accelerometer2RMS', 'Current',
               'Pressure', 'Temperature', 'Thermocouple',
               'Voltage', 'Volume Flow RateRMS']

# KPI values
total = len(full_data)
total_anomalies = int(full_data['anomaly'].sum())
anomaly_rate = round(full_data['anomaly'].mean() * 100, 1)
best_auc = 0.976

# Colours
BLUE  = '#2E75B6'
RED   = '#e74c3c'
GREEN = '#27ae60'
DARK  = '#1F4E79'
ORANGE = '#e67e22'

# App
app = Dash(__name__)

app.layout = html.Div(
    style={'fontFamily': 'Arial', 'backgroundColor': '#f0f4f8', 'padding': '20px'},
    children=[

        # Title
        html.H1('Industrial Anomaly Detection Dashboard',
                style={'textAlign': 'center', 'color': DARK, 'marginBottom': '5px'}),
        html.P('SKAB Water Circulation System — Real-Time Sensor Monitoring',
               style={'textAlign': 'center', 'color': '#666', 'marginBottom': '25px'}),

        # KPI Cards
        html.Div(
            style={'display': 'flex', 'gap': '20px', 'marginBottom': '25px', 'justifyContent': 'center'},
            children=[
                html.Div(
                    style={'backgroundColor': 'white', 'borderRadius': '10px', 'padding': '20px',
                           'textAlign': 'center', 'flex': '1',
                           'boxShadow': '0 2px 8px rgba(0,0,0,0.1)',
                           'borderTop': '4px solid ' + BLUE},
                    children=[
                        html.H2(str(total), style={'color': BLUE, 'margin': '0', 'fontSize': '36px'}),
                        html.P('Total Readings', style={'color': '#666', 'margin': '5px 0 0 0'})
                    ]
                ),
                html.Div(
                    style={'backgroundColor': 'white', 'borderRadius': '10px', 'padding': '20px',
                           'textAlign': 'center', 'flex': '1',
                           'boxShadow': '0 2px 8px rgba(0,0,0,0.1)',
                           'borderTop': '4px solid ' + RED},
                    children=[
                        html.H2(str(total_anomalies), style={'color': RED, 'margin': '0', 'fontSize': '36px'}),
                        html.P('Anomalies Detected', style={'color': '#666', 'margin': '5px 0 0 0'})
                    ]
                ),
                html.Div(
                    style={'backgroundColor': 'white', 'borderRadius': '10px', 'padding': '20px',
                           'textAlign': 'center', 'flex': '1',
                           'boxShadow': '0 2px 8px rgba(0,0,0,0.1)',
                           'borderTop': '4px solid ' + ORANGE},
                    children=[
                        html.H2(str(anomaly_rate) + '%', style={'color': ORANGE, 'margin': '0', 'fontSize': '36px'}),
                        html.P('Anomaly Rate', style={'color': '#666', 'margin': '5px 0 0 0'})
                    ]
                ),
                html.Div(
                    style={'backgroundColor': 'white', 'borderRadius': '10px', 'padding': '20px',
                           'textAlign': 'center', 'flex': '1',
                           'boxShadow': '0 2px 8px rgba(0,0,0,0.1)',
                           'borderTop': '4px solid ' + GREEN},
                    children=[
                        html.H2(str(best_auc), style={'color': GREEN, 'margin': '0', 'fontSize': '36px'}),
                        html.P('Best AUC-ROC (Autoencoder)', style={'color': '#666', 'margin': '5px 0 0 0'})
                    ]
                ),
            ]
        ),

        # Sensor chart
        html.Div(
            style={'backgroundColor': 'white', 'borderRadius': '10px', 'padding': '20px',
                   'marginBottom': '25px', 'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'},
            children=[
                html.H3('Sensor Readings with Anomaly Flags',
                        style={'color': DARK, 'marginTop': '0'}),
                html.Label('Select Sensor:', style={'fontWeight': 'bold', 'color': '#333'}),
                dcc.Dropdown(
                    id='sensor-dropdown',
                    options=[{'label': s, 'value': s} for s in sensor_cols],
                    value='Temperature',
                    style={'marginBottom': '15px', 'width': '50%'}
                ),
                dcc.Graph(id='sensor-chart')
            ]
        ),

        # Bottom row
        html.Div(
            style={'display': 'flex', 'gap': '20px', 'marginBottom': '25px'},
            children=[

                # Model comparison chart
                html.Div(
                    style={'backgroundColor': 'white', 'borderRadius': '10px', 'padding': '20px',
                           'flex': '1', 'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'},
                    children=[
                        html.H3('Model Comparison', style={'color': DARK, 'marginTop': '0'}),
                        dcc.Graph(
                            figure=go.Figure(data=[
                                go.Bar(
                                    name='F1 Score',
                                    x=model_results['Model'],
                                    y=model_results['F1 Score'],
                                    marker_color=[RED, ORANGE, GREEN]
                                ),
                                go.Bar(
                                    name='AUC-ROC',
                                    x=model_results['Model'],
                                    y=model_results['AUC-ROC'],
                                    marker_color=['#c0392b', '#d35400', '#1e8449']
                                )
                            ]).update_layout(
                                barmode='group',
                                plot_bgcolor='white',
                                paper_bgcolor='white',
                                legend=dict(orientation='h', y=-0.25),
                                margin=dict(t=20, b=100),
                                yaxis=dict(range=[0, 1.1])
                            ),
                            style={'height': '340px'}
                        )
                    ]
                ),

                # Anomaly timeline
                html.Div(
                    style={'backgroundColor': 'white', 'borderRadius': '10px', 'padding': '20px',
                           'flex': '1', 'boxShadow': '0 2px 8px rgba(0,0,0,0.1)'},
                    children=[
                        html.H3('Anomaly Timeline', style={'color': DARK, 'marginTop': '0'}),
                        dcc.Graph(
                            figure=go.Figure(data=[
                                go.Scatter(
                                    x=full_data.index,
                                    y=full_data['anomaly'],
                                    mode='lines',
                                    fill='tozeroy',
                                    line=dict(color=RED, width=1),
                                    fillcolor='rgba(231,76,60,0.3)',
                                    name='Anomaly'
                                )
                            ]).update_layout(
                                plot_bgcolor='white',
                                paper_bgcolor='white',
                                yaxis=dict(title='Anomaly (1=Yes)', range=[-0.1, 1.3]),
                                xaxis=dict(title='Time'),
                                margin=dict(t=20, b=40)
                            ),
                            style={'height': '340px'}
                        )
                    ]
                ),
            ]
        ),
    ]
)


@app.callback(Output('sensor-chart', 'figure'), Input('sensor-dropdown', 'value'))
def update_sensor_chart(selected_sensor):
    anomaly = full_data[full_data['anomaly'] == 1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=full_data.index,
        y=full_data[selected_sensor],
        mode='lines',
        name='Sensor Reading',
        line=dict(color=BLUE, width=1)
    ))
    fig.add_trace(go.Scatter(
        x=anomaly.index,
        y=anomaly[selected_sensor],
        mode='markers',
        name='Anomaly',
        marker=dict(color=RED, size=6, symbol='x')
    ))
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis_title='Time',
        yaxis_title=selected_sensor,
        legend=dict(orientation='h', y=-0.2),
        margin=dict(t=10, b=60)
    )
    return fig


if __name__ == '__main__':
    app.run(debug=True, port=8050)