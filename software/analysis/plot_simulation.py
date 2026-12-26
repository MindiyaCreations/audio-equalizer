import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
import sys

def view_simulation(file_path):
    print(f"Reading data from {file_path}...")
    try:
        # Use latin1 to safely handle the degree symbol regardless of exact encoding
        with open(file_path, 'r', encoding='latin1') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: Could not find file {file_path}")
        sys.exit(1)
        
    if not lines:
        print("Error: File is empty")
        sys.exit(1)
        
    header = lines[0].strip().split('\t')
    
    freqs = []
    # Initialize dictionaries for magnitude and phase
    data_mag = {col: [] for col in header[1:]}
    data_phase = {col: [] for col in header[1:]}
    
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.strip().split('\t')
        freqs.append(float(parts[0]))
        
        for i, col in enumerate(header[1:]):
            val_str = parts[i+1].strip('()')
            if ',' in val_str:
                mag_str, phase_str = val_str.split(',')
                mag = float(mag_str.replace('dB', ''))
                # Remove any non-numeric characters from phase (like the degree symbol)
                phase = float(re.sub(r'[^\d\.\+\-eE]', '', phase_str))
                
                data_mag[col].append(mag)
                data_phase[col].append(phase)
            
    print("Plotting data...")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.1,
                        subplot_titles=('AC Sweep: Magnitude Response', 'AC Sweep: Phase Response'))
    
    for col in header[1:]:
        if data_mag[col]:
            # Magnitude trace
            fig.add_trace(
                go.Scatter(x=freqs, y=data_mag[col], mode='lines', name=col, legendgroup=col),
                row=1, col=1
            )
            # Phase trace (hide duplicate legend entries)
            fig.add_trace(
                go.Scatter(x=freqs, y=data_phase[col], mode='lines', name=col, legendgroup=col, showlegend=False),
                row=2, col=1
            )
        
    # Configure logarithmic x-axis for both subplots
    fig.update_xaxes(type="log", row=1, col=1)
    fig.update_xaxes(type="log", title_text="Frequency (Hz)", row=2, col=1)
    
    # Configure y-axes
    fig.update_yaxes(title_text="Magnitude (dB)", row=1, col=1)
    fig.update_yaxes(title_text="Phase (degrees)", row=2, col=1)
    
    fig.update_layout(
        height=800,
        title_text=f"Simulation Results: {file_path}",
        hovermode="x unified" # Shows the values of all traces at the hovered frequency
    )
    
    # Save the interactive plot as an HTML file
    html_out = file_path.rsplit('.', 1)[0] + '.html'
    fig.write_html(html_out)
    print(f"Interactive plot successfully saved to {html_out}")
    
    fig.show()

if __name__ == "__main__":
    file_to_view = 'parallel.txt'
    if len(sys.argv) > 1:
        file_to_view = sys.argv[1]
    view_simulation(file_to_view)
