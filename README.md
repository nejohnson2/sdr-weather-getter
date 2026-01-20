# NOAA Weather Satellite Receiver

Receive and decode APT (Automatic Picture Transmission) weather images from NOAA satellites using an RTL-SDR USB dongle. Features satellite pass prediction, real-time waterfall display, and optional GPU acceleration.

## Features

- Receive live weather images from NOAA 15, 18, and 19 satellites
- APT signal decoding with automatic image generation
- Satellite pass prediction for your location
- Real-time waterfall/spectrum display
- GPU acceleration using Apple's MLX (Apple Silicon)
- Frequency scanning to find active satellites
- Decode from pre-recorded WAV files

## Supported Satellites

| Satellite | Frequency | Status |
|-----------|-----------|--------|
| NOAA-15   | 137.620 MHz | Active |
| NOAA-18   | 137.9125 MHz | Active |
| NOAA-19   | 137.100 MHz | Active |

## Requirements

### Hardware
- RTL-SDR USB dongle (RTL2832U based, e.g., R820T/R820T2 tuner)
- Antenna tuned for 137 MHz (V-dipole, QFH, or turnstile recommended)

### Software Prerequisites

#### macOS
```bash
# Install Homebrew if not already installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install RTL-SDR drivers
brew install librtlsdr

# Install Python dependencies
pip install -r requirements.txt

# Optional: GPU acceleration (Apple Silicon only)
pip install mlx
```

#### Linux (Debian/Ubuntu)
```bash
# Install RTL-SDR drivers and dependencies
sudo apt-get update
sudo apt-get install rtl-sdr librtlsdr-dev

# Blacklist default DVB drivers (required for RTL-SDR)
echo 'blacklist dvb_usb_rtl28xxu' | sudo tee /etc/modprobe.d/blacklist-rtlsdr.conf
sudo modprobe -r dvb_usb_rtl28xxu

# Install Python dependencies
pip install -r requirements.txt
```

#### Windows
1. Download and install [Zadig](https://zadig.akeo.ie/)
2. Plug in RTL-SDR, run Zadig, select "Bulk-In, Interface 0"
3. Install WinUSB driver
4. Install Python dependencies:
```cmd
pip install -r requirements.txt
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/weather-getter.git
cd weather-getter

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```bash
# Check if RTL-SDR is connected
python noaa_receiver.py --check

# Show upcoming satellite passes for your location
python noaa_receiver.py --passes --lat 40.7128 --lon -74.0060

# Receive from NOAA-19 for 10 minutes
python noaa_receiver.py --satellite NOAA-19 --duration 600
```

## Usage

### Check RTL-SDR Connection
```bash
python noaa_receiver.py --check
```
Displays device status, tuner type, and supported gain range.

### Satellite Pass Prediction
```bash
# Using explicit coordinates
python noaa_receiver.py --passes --lat 40.7128 --lon -74.0060

# Auto-detect location from IP address
python noaa_receiver.py --passes --auto-location

# Show passes for next 48 hours with minimum 20° elevation
python noaa_receiver.py --passes --lat 40.7128 --lon -74.0060 --hours 48 --min-elevation 20
```
Times are displayed in your local timezone.

### Real-time Waterfall Display
```bash
# View spectrum for NOAA-19 frequency
python noaa_receiver.py --waterfall --satellite NOAA-19

# Standalone waterfall with custom settings
python waterfall.py --freq 137.1 --gain 40 --colormap thermal
```

### Basic Reception
```bash
# Receive from NOAA-19 for 10 minutes (default)
python noaa_receiver.py

# Receive from a specific satellite
python noaa_receiver.py --satellite NOAA-15

# Receive for 15 minutes with manual gain
python noaa_receiver.py --duration 900 --gain 40
```

### Scan for Active Satellites
```bash
python noaa_receiver.py --scan
```
Scans all NOAA frequencies and reports signal strength.

### Decode from Existing WAV File
```bash
python noaa_receiver.py --from-wav recording.wav
```

### GPU Acceleration
GPU acceleration is enabled by default on Apple Silicon Macs with MLX installed:
```bash
# Disable GPU (use CPU only)
python noaa_receiver.py --no-gpu

# Benchmark GPU vs CPU
python gpu_processor.py --duration 10
```

## Command Line Options

| Option | Description |
|--------|-------------|
| `--check` | Check RTL-SDR connection status |
| `-s, --satellite` | Satellite to receive (NOAA-15, NOAA-18, NOAA-19) |
| `-d, --duration` | Recording duration in seconds (default: 600) |
| `-g, --gain` | RTL-SDR gain in dB or 'auto' |
| `-p, --ppm` | Frequency correction in PPM |
| `--scan` | Scan all frequencies to find active satellites |
| `-w, --from-wav` | Decode from existing WAV file |
| `-o, --output` | Output filename for decoded image |
| `--no-display` | Don't display image, just save it |
| `--no-gpu` | Disable GPU acceleration |
| `--passes` | Show upcoming satellite passes |
| `--lat` | Observer latitude (positive = North) |
| `--lon` | Observer longitude (positive = East) |
| `--hours` | Hours ahead to predict passes (default: 24) |
| `--min-elevation` | Minimum pass elevation in degrees (default: 10) |
| `--auto-location` | Detect location from IP address |
| `--waterfall` | Show real-time waterfall display |

## Project Structure

```
weather-getter/
├── noaa_receiver.py    # Main receiver and CLI interface
├── apt_decoder.py      # APT signal decoder
├── visualizer.py       # Image visualization and enhancement
├── pass_predictor.py   # Satellite pass prediction using TLE data
├── waterfall.py        # Real-time spectrum/waterfall display
├── gpu_processor.py    # GPU-accelerated signal processing (MLX)
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── output/             # Decoded images (created automatically)
```

### Module Descriptions

#### noaa_receiver.py
Main entry point. Handles RTL-SDR initialization, signal reception, FM demodulation, and orchestrates the decoding pipeline. Includes device connection checking and frequency scanning.

#### apt_decoder.py
Decodes APT (Automatic Picture Transmission) signals. Performs AM demodulation, sync pattern detection, and line extraction to convert audio into raw image data.

#### visualizer.py
Post-processes decoded images. Provides channel separation (visible/infrared), histogram equalization, pseudocolor thermal mapping, and composite image generation.

#### pass_predictor.py
Predicts satellite passes using TLE (Two-Line Element) orbital data from Celestrak. Calculates rise/set times, maximum elevation, and azimuth for each pass. Displays times in local timezone.

#### waterfall.py
Real-time spectrum analyzer with waterfall display. Shows live RF spectrum and signal history using matplotlib animation. Useful for finding signals and monitoring reception quality.

#### gpu_processor.py
Optional GPU-accelerated signal processing using Apple's MLX framework. Provides accelerated FM/AM demodulation and FFT computation on Apple Silicon. Falls back to CPU (NumPy/SciPy) if MLX is unavailable.

## Output

Decoded images are saved to the `output/` directory:
- `noaa_YYYYMMDD_HHMMSS.wav` - Raw audio recording
- `noaa_YYYYMMDD_HHMMSS.png` - Decoded APT image

The APT image contains two channels side-by-side:
- **Channel A (left)**: Visible or near-infrared imagery
- **Channel B (right)**: Thermal infrared imagery

## Tips for Best Results

1. **Timing**: Use `--passes` to find when satellites are overhead
2. **Antenna**: A proper 137 MHz antenna makes a huge difference. DIY V-dipole works well
3. **Elevation**: Best reception when satellite is above 30° elevation (marked with ** or ***)
4. **Pass Duration**: A good overhead pass lasts 10-15 minutes
5. **Gain**: Start with auto gain, then experiment with manual settings (typically 30-45 dB)
6. **PPM Correction**: Determine your RTL-SDR's frequency offset using a known signal

## Troubleshooting

### "No RTL-SDR device found"
- Ensure the dongle is plugged in
- Run `python noaa_receiver.py --check` for diagnostics
- On Linux, ensure DVB drivers are blacklisted
- On macOS, ensure librtlsdr is installed: `brew install librtlsdr`

### "No module named 'pkg_resources'"
Python 3.12+ requires setuptools for pyrtlsdr:
```bash
pip install setuptools
```

### Library not found errors
On macOS Apple Silicon:
```bash
export DYLD_LIBRARY_PATH=/opt/homebrew/lib:$DYLD_LIBRARY_PATH
```

### Weak or No Signal
- Check antenna connection and orientation
- Verify satellite is currently passing overhead (`--passes`)
- Increase gain setting
- Move away from buildings/interference sources

### Noisy/Corrupted Image
- Signal may have been too weak
- Try recording during a higher elevation pass (>30°)
- Adjust gain settings
- Check for local RF interference

### "No passes above 10° in the next 24 hours"
- This is rare - verify your coordinates are correct
- Try increasing `--hours` to search further ahead
- Check internet connection (TLE data is fetched from Celestrak)

## License

MIT License
