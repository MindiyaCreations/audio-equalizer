import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os

excel_file = 'AnalogData.xlsx'
df = pd.read_excel(excel_file, sheet_name='Init', header=None)

# Find rows where column 3 is 'CH1'
ch1_indices = df[df[3] == 'CH1'].index.tolist()

filters_data = []

# Iterate through all available filters
for i, start_idx in enumerate(ch1_indices):
    end_idx = len(df)
    for j in range(start_idx + 1, len(df)):
        if pd.isna(df.iloc[j, 0]):
            end_idx = j
            break
            
    block = df.iloc[start_idx+1:end_idx]
    
    # x: col 1 (Frequency), y: col 3 (Power)
    x = pd.to_numeric(block[1], errors='coerce').dropna()
    y = pd.to_numeric(block[3], errors='coerce').dropna()
    
    valid_idx = x.index.intersection(y.index)
    x = x.loc[valid_idx]
    y = y.loc[valid_idx]
    
    # The last 2 data points are the cutoff frequencies
    if len(x) >= 2:
        cutoff_x = x.iloc[-2:].values
    else:
        cutoff_x = []
        
    # Sort by X to make sure the plot is a continuous line without looping back
    sorted_idx = np.argsort(x.values)
    x_sorted = x.values[sorted_idx]
    y_sorted = y.values[sorted_idx] * 10
    
    filters_data.append({
        'x': x_sorted,
        'y': y_sorted,
        'cutoff_x': cutoff_x,
        'name': f'Filter {i+1}'
    })

colors = ['blue', 'green', 'red', 'purple', 'orange', 'cyan', 'magenta']

fig = go.Figure()

trace_indices = []
current_trace_idx = 0

# Track global min and max y for vertical cutoff lines
all_y = []
for data in filters_data:
    all_y.extend(data['y'])
    
y_min = min(all_y) - 2 if all_y else -20
y_max = max(all_y) + 2 if all_y else 10

# # Fixed y range for the plot and vertical lines
# y_min = -20
# y_max = 5

for i, data in enumerate(filters_data):
    color = colors[i % len(colors)]
    filter_traces = []
    
    # Main line
    fig.add_trace(go.Scatter(
        x=data['x'], 
        y=data['y'], 
        mode='lines+markers',
        name=data['name'],
        marker=dict(color=color, size=6),
        line=dict(color=color)
    ))
    filter_traces.append(current_trace_idx)
    current_trace_idx += 1
    
    # Cutoff lines
    for cx in data['cutoff_x']:
        fig.add_trace(go.Scatter(
            x=[cx, cx],
            y=[y_min, y_max],
            mode='lines',
            name=f"{data['name']} cutoff",
            line=dict(color=color, dash='dash'),
            opacity=0.6,
            showlegend=False,
            hoverinfo='skip'
        ))
        filter_traces.append(current_trace_idx)
        current_trace_idx += 1
        
    trace_indices.append(filter_traces)

# Add the -3.0 dB horizontal line
x_min = min([min(d['x']) for d in filters_data]) if filters_data else 1
x_max = max([max(d['x']) for d in filters_data]) if filters_data else 1000

fig.add_trace(go.Scatter(
    x=[x_min, x_max],
    y=[-3.0, -3.0],
    mode='lines',
    name='-3.0 Power Level',
    line=dict(color='black', width=2),
    showlegend=True,
    hoverinfo='skip'
))
hline_idx = current_trace_idx

# Create updatemenus (Tabs/Buttons)
buttons = []

# "Final Plot" button (shows all)
buttons.append(dict(
    label='Final Plot',
    method='update',
    args=[{'visible': [True] * len(fig.data)},
          {'title': 'All Filter Responses with Cut-off Frequencies'}]
))

# Individual filter buttons
for i, data in enumerate(filters_data):
    # Determine which traces should be visible
    visible = [False] * len(fig.data)
    
    # Enable traces for this specific filter
    for idx in trace_indices[i]:
        visible[idx] = True
        
    # Always show the horizontal line
    visible[hline_idx] = True
    
    buttons.append(dict(
        label=data['name'],
        method='update',
        args=[{'visible': visible},
              {'title': f"{data['name']} Response"}]
    ))

# Layout update
fig.update_layout(
    updatemenus=[dict(
        type='buttons',
        direction='right',
        x=0.0,
        xanchor='left',
        y=1.1,
        yanchor='bottom',
        showactive=True,
        buttons=buttons,
        pad={"r": 10, "t": 10},
    )],
    title='All Filter Responses with Cut-off Frequencies',
    xaxis=dict(title='Frequency (Hz)', type='log'),
    # yaxis=dict(title='Power (dB)', range=[-20, 5]),
    yaxis=dict(title='Power (dB)'),
    hovermode='x unified',
    template='plotly_white',
    margin=dict(t=100) # give some space for the buttons
)

# Save to HTML and show
output_path = 'filter_responses.html'
fig.write_html(output_path)
print(f"Interactive plot successfully saved to {output_path}")

fig.show()
