#!/usr/bin/env python3
"""
NOAA APT Satellite Weather Image Receiver and Decoder

This script uses an RTL-SDR dongle to receive APT (Automatic Picture Transmission)
signals from NOAA weather satellites (NOAA 15, 18, 19) and decode them into images.

Author: Weather Getter Project
License: MIT
"""

import numpy as np
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    from rtlsdr import RtlSdr
except ImportError as e:
    print("ERROR: Failed to import rtlsdr module")
    print(f"       Import error: {e}")
    print("\nThis usually means librtlsdr (the C library) is not installed.")
    print("\nTo fix on macOS:    brew install librtlsdr")
    print("To fix on Linux:    sudo apt-get install librtlsdr-dev")
    print("To fix on Windows:  Install Zadig driver (see README.md)")
    print("\nIf librtlsdr is installed but not found, try:")
    print("  export DYLD_LIBRARY_PATH=/opt/homebrew/lib:$DYLD_LIBRARY_PATH  # macOS Apple Silicon")
    print("  export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH          # Linux")
    sys.exit(1)

try:
    from scipy import signal
    from scipy.io import wavfile
except ImportError:
    print("ERROR: scipy not installed. Run: pip install scipy")
    sys.exit(1)

from apt_decoder import APTDecoder
from visualizer import APTVisualizer

# Try to import GPU processor
try:
    from gpu_processor import GPUSignalProcessor, MLX_AVAILABLE
    GPU_AVAILABLE = MLX_AVAILABLE
except ImportError:
    GPU_AVAILABLE = False
    GPUSignalProcessor = None


def check_rtlsdr_connection():
    """
    Check if an RTL-SDR device is connected and accessible.

    Returns:
        Tuple of (is_connected: bool, device_info: dict or error_message: str)
    """
    device_info = {
        "connected": False,
        "device_index": None,
        "name": None,
        "manufacturer": None,
        "product": None,
        "serial": None,
        "tuner_type": None,
        "supported_gains": [],
        "error": None,
    }

    try:
        # Try to open the device
        sdr = RtlSdr()

        # Get device information
        device_info["connected"] = True
        device_info["device_index"] = 0

        # Read basic properties
        device_info["tuner_type"] = sdr.get_tuner_type()
        device_info["supported_gains"] = list(sdr.get_gains())

        # Set device name based on tuner type
        device_info["name"] = "RTL2832U"

        # Test basic functionality
        sdr.sample_rate = 1.024e6
        sdr.center_freq = 137.1e6
        sdr.gain = "auto"

        # Read a small sample to verify it works
        test_samples = sdr.read_samples(1024)
        if len(test_samples) > 0:
            device_info["test_read"] = "OK"
        else:
            device_info["test_read"] = "Failed"

        sdr.close()
        return True, device_info

    except IOError as e:
        error_msg = str(e)
        device_info["error"] = error_msg

        if "No supported devices found" in error_msg or "Could not open" in error_msg:
            device_info["diagnosis"] = "No RTL-SDR device detected"
            device_info["suggestions"] = [
                "Ensure the RTL-SDR dongle is plugged into a USB port",
                "Try a different USB port or cable",
                "Check if the device is recognized by the OS (lsusb on Linux, System Information on macOS)",
            ]
        elif "Permission denied" in error_msg or "access" in error_msg.lower():
            device_info["diagnosis"] = "Permission denied accessing device"
            device_info["suggestions"] = [
                "On Linux: Add udev rules for RTL-SDR or run with sudo",
                "On macOS: Check System Preferences > Security & Privacy",
                "Ensure no other application is using the device",
            ]
        elif "busy" in error_msg.lower():
            device_info["diagnosis"] = "Device is busy (in use by another application)"
            device_info["suggestions"] = [
                "Close other SDR applications (SDR#, GQRX, CubicSDR, etc.)",
                "Check for background processes using the device",
            ]
        else:
            device_info["diagnosis"] = "Unknown error"
            device_info["suggestions"] = [
                "Ensure RTL-SDR drivers are installed",
                "On Linux: blacklist dvb_usb_rtl28xxu kernel module",
                "Try reinstalling pyrtlsdr: pip install --force-reinstall pyrtlsdr",
            ]

        return False, device_info

    except Exception as e:
        device_info["error"] = str(e)
        device_info["diagnosis"] = "Unexpected error"
        device_info["suggestions"] = [
            "Check that pyrtlsdr is installed correctly",
            "Verify librtlsdr is installed on your system",
        ]
        return False, device_info


def print_device_status(connected, info):
    """
    Print RTL-SDR device status in a formatted way.

    Args:
        connected: Boolean indicating if device is connected
        info: Device info dictionary from check_rtlsdr_connection()
    """
    print("\n" + "=" * 50)
    print("RTL-SDR Device Status")
    print("=" * 50)

    # Map tuner type codes to names
    tuner_names = {
        1: "E4000",
        2: "FC0012",
        3: "FC0013",
        4: "FC2580",
        5: "R820T",
        6: "R828D",
    }

    if connected:
        print(f"  Status:        CONNECTED")
        print(f"  Device Index:  {info.get('device_index', 'N/A')}")
        tuner_type = info.get('tuner_type', 'N/A')
        tuner_name = tuner_names.get(tuner_type, f"Unknown ({tuner_type})")
        print(f"  Tuner Type:    {tuner_name}")
        print(f"  Test Read:     {info.get('test_read', 'N/A')}")

        gains = info.get("supported_gains", [])
        if gains:
            # Gains are reported in tenths of dB, so divide by 10
            min_gain = min(gains) / 10.0
            max_gain = max(gains) / 10.0
            print(f"  Gain Range:    {min_gain:.1f} - {max_gain:.1f} dB")
            print(f"  Gain Steps:    {len(gains)} available settings")

        print("\n  Device is ready for reception!")

    else:
        print(f"  Status:        NOT CONNECTED")
        print(f"  Error:         {info.get('error', 'Unknown')}")
        print(f"  Diagnosis:     {info.get('diagnosis', 'Unknown')}")

        suggestions = info.get("suggestions", [])
        if suggestions:
            print("\n  Suggestions:")
            for i, suggestion in enumerate(suggestions, 1):
                print(f"    {i}. {suggestion}")

    print("=" * 50 + "\n")


# NOAA Satellite frequencies (MHz)
NOAA_SATELLITES = {
    "NOAA-15": 137.620e6,
    "NOAA-18": 137.9125e6,
    "NOAA-19": 137.100e6,
}

# APT signal parameters
APT_SAMPLE_RATE = 1.024e6  # 1.024 MHz sample rate for RTL-SDR
APT_AUDIO_RATE = 11025     # Standard APT audio rate
APT_BANDWIDTH = 34e3       # APT signal bandwidth (~34 kHz)


class NOAAReceiver:
    """RTL-SDR based NOAA APT signal receiver."""

    def __init__(self, satellite="NOAA-19", gain="auto", ppm_correction=0, use_gpu=True):
        """
        Initialize the NOAA receiver.

        Args:
            satellite: Satellite name (NOAA-15, NOAA-18, or NOAA-19)
            gain: RTL-SDR gain setting ("auto" or float in dB)
            ppm_correction: Frequency correction in PPM
            use_gpu: Whether to use GPU acceleration if available
        """
        self.satellite = satellite
        self.frequency = NOAA_SATELLITES.get(satellite, NOAA_SATELLITES["NOAA-19"])
        self.gain = gain
        self.ppm_correction = ppm_correction
        self.sdr = None
        self.decoder = APTDecoder()
        self.visualizer = APTVisualizer()

        # Initialize GPU processor if available and requested
        self.use_gpu = use_gpu and GPU_AVAILABLE
        if self.use_gpu:
            self.gpu_processor = GPUSignalProcessor(use_gpu=True)
            print("GPU acceleration enabled (MLX)")
        else:
            self.gpu_processor = None
            if use_gpu and not GPU_AVAILABLE:
                print("GPU acceleration not available, using CPU")

    def initialize_sdr(self):
        """Initialize the RTL-SDR device."""
        try:
            self.sdr = RtlSdr()

            # Configure SDR parameters
            self.sdr.sample_rate = APT_SAMPLE_RATE
            self.sdr.center_freq = self.frequency

            # Only set freq_correction if non-zero (librtlsdr 2.x has issues with 0)
            if self.ppm_correction != 0:
                try:
                    self.sdr.freq_correction = self.ppm_correction
                except Exception as e:
                    print(f"  Warning: Could not set PPM correction: {e}")

            if self.gain == "auto":
                self.sdr.gain = "auto"
            else:
                self.sdr.gain = float(self.gain)

            print(f"RTL-SDR initialized successfully")
            print(f"  Satellite: {self.satellite}")
            print(f"  Frequency: {self.frequency / 1e6:.4f} MHz")
            print(f"  Sample rate: {self.sdr.sample_rate / 1e6:.3f} MHz")
            print(f"  Gain: {self.sdr.gain}")

            return True

        except Exception as e:
            print(f"ERROR: Failed to initialize RTL-SDR: {e}")
            print("\nTroubleshooting tips:")
            print("  1. Ensure RTL-SDR is plugged in")
            print("  2. Check that rtl-sdr drivers are installed")
            print("  3. On Linux, you may need to blacklist dvb_usb_rtl28xxu")
            print("  4. Try running with sudo if permission denied")
            return False

    def receive_signal(self, duration_seconds=600, callback=None):
        """
        Receive APT signal for specified duration.

        Args:
            duration_seconds: Recording duration in seconds (default 10 minutes)
            callback: Optional callback function for progress updates

        Returns:
            numpy array of demodulated audio samples
        """
        if not self.sdr:
            if not self.initialize_sdr():
                return None

        print(f"\nReceiving signal for {duration_seconds} seconds...")
        print("Press Ctrl+C to stop early\n")

        # Calculate number of samples needed
        num_samples = int(APT_SAMPLE_RATE * duration_seconds)
        chunk_size = 256 * 1024  # Read in 256K chunks

        all_samples = []
        samples_received = 0
        start_time = time.time()

        try:
            while samples_received < num_samples:
                # Read samples from SDR
                samples = self.sdr.read_samples(chunk_size)
                all_samples.append(samples)
                samples_received += len(samples)

                # Progress update
                elapsed = time.time() - start_time
                progress = min(100, (samples_received / num_samples) * 100)

                if callback:
                    callback(progress, elapsed)
                else:
                    print(f"\rProgress: {progress:.1f}% | Elapsed: {elapsed:.1f}s", end="")

        except KeyboardInterrupt:
            print("\n\nReceiving stopped by user")

        print(f"\n\nReceived {samples_received} samples ({samples_received / APT_SAMPLE_RATE:.1f} seconds)")

        # Concatenate all samples
        raw_samples = np.concatenate(all_samples)

        # Demodulate FM signal to get audio
        audio = self._fm_demodulate(raw_samples)

        return audio

    def _fm_demodulate(self, samples):
        """
        FM demodulate the received IQ samples.

        Args:
            samples: Complex IQ samples from RTL-SDR

        Returns:
            Demodulated audio samples
        """
        # Use GPU acceleration if available
        if self.use_gpu and self.gpu_processor:
            print("Demodulating FM signal (GPU accelerated)...")
            audio = self.gpu_processor.fm_demodulate(
                samples, APT_SAMPLE_RATE, APT_AUDIO_RATE, APT_BANDWIDTH
            )
            print(f"Demodulated to {len(audio)} audio samples at {APT_AUDIO_RATE} Hz")
            return audio

        # CPU fallback
        print("Demodulating FM signal (CPU)...")

        # Apply low-pass filter to isolate APT signal
        nyq = APT_SAMPLE_RATE / 2
        cutoff = APT_BANDWIDTH / nyq
        b, a = signal.butter(5, cutoff, btype='low')
        filtered = signal.filtfilt(b, a, samples)

        # FM demodulation using differentiation
        # Phase difference between consecutive samples
        demod = np.angle(filtered[1:] * np.conj(filtered[:-1]))

        # Decimate to audio rate
        decimation = int(APT_SAMPLE_RATE / APT_AUDIO_RATE)
        audio = signal.decimate(demod, decimation)

        # Normalize audio
        audio = audio / np.max(np.abs(audio))

        print(f"Demodulated to {len(audio)} audio samples at {APT_AUDIO_RATE} Hz")

        return audio

    def save_audio(self, audio, filename=None):
        """Save demodulated audio to WAV file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"noaa_{self.satellite.lower().replace('-', '')}_{timestamp}.wav"

        # Convert to 16-bit integer
        audio_int = (audio * 32767).astype(np.int16)
        wavfile.write(filename, APT_AUDIO_RATE, audio_int)
        print(f"Audio saved to: {filename}")
        return filename

    def process_and_decode(self, audio):
        """
        Process audio and decode APT image.

        Args:
            audio: Demodulated audio samples

        Returns:
            Decoded image as numpy array
        """
        print("\nDecoding APT signal...")
        image = self.decoder.decode(audio, APT_AUDIO_RATE)
        return image

    def visualize(self, image, save_path=None):
        """
        Visualize the decoded APT image.

        Args:
            image: Decoded image array
            save_path: Optional path to save the image
        """
        self.visualizer.display(image, self.satellite, save_path)

    def close(self):
        """Close the SDR device."""
        if self.sdr:
            self.sdr.close()
            self.sdr = None
            print("RTL-SDR closed")


def scan_satellites(receiver, scan_duration=30):
    """
    Scan all NOAA frequencies to find active signals.

    Args:
        receiver: NOAAReceiver instance
        scan_duration: Duration to scan each frequency in seconds
    """
    print("\n=== Scanning NOAA Satellite Frequencies ===\n")

    # Initialize SDR first
    if not receiver.sdr:
        if not receiver.initialize_sdr():
            print("ERROR: Could not initialize RTL-SDR for scanning")
            return None, {}

    signal_strengths = {}

    for sat_name, freq in NOAA_SATELLITES.items():
        print(f"Scanning {sat_name} at {freq/1e6:.4f} MHz...")

        try:
            receiver.frequency = freq
            receiver.sdr.center_freq = freq

            # Small delay to let the tuner settle
            time.sleep(0.1)

            # Quick sample to measure signal strength
            samples = receiver.sdr.read_samples(256 * 1024)
            power = np.mean(np.abs(samples) ** 2)
            power_db = 10 * np.log10(power + 1e-10)

            signal_strengths[sat_name] = power_db
            print(f"  Signal power: {power_db:.1f} dB")

        except Exception as e:
            print(f"  ERROR scanning {sat_name}: {e}")
            signal_strengths[sat_name] = -100  # Mark as very weak

    if not signal_strengths or all(v == -100 for v in signal_strengths.values()):
        print("\nERROR: Could not scan any frequencies")
        return None, signal_strengths

    # Find strongest signal
    strongest = max(signal_strengths, key=signal_strengths.get)
    print(f"\nStrongest signal: {strongest} ({signal_strengths[strongest]:.1f} dB)")

    return strongest, signal_strengths


def main():
    parser = argparse.ArgumentParser(
        description="NOAA APT Satellite Weather Image Receiver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --check
  %(prog)s --satellite NOAA-19 --duration 600
  %(prog)s --scan
  %(prog)s --from-wav recording.wav
  %(prog)s --satellite NOAA-15 --gain 40 --ppm 56
  %(prog)s --passes --lat 40.7128 --lon -74.0060
  %(prog)s --waterfall --satellite NOAA-19
        """
    )

    parser.add_argument(
        "--satellite", "-s",
        choices=["NOAA-15", "NOAA-18", "NOAA-19"],
        default="NOAA-19",
        help="Satellite to receive (default: NOAA-19)"
    )

    parser.add_argument(
        "--duration", "-d",
        type=int,
        default=600,
        help="Recording duration in seconds (default: 600 = 10 minutes)"
    )

    parser.add_argument(
        "--gain", "-g",
        default="auto",
        help="RTL-SDR gain in dB or 'auto' (default: auto)"
    )

    parser.add_argument(
        "--ppm", "-p",
        type=int,
        default=0,
        help="Frequency correction in PPM (default: 0)"
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Check if RTL-SDR device is connected and working"
    )

    parser.add_argument(
        "--scan",
        action="store_true",
        help="Scan all NOAA frequencies to find active satellites"
    )

    parser.add_argument(
        "--from-wav", "-w",
        type=str,
        help="Decode from existing WAV file instead of live reception"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output filename for decoded image"
    )

    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't display the image (just save it)"
    )

    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU acceleration (use CPU only)"
    )

    # Pass prediction arguments
    parser.add_argument(
        "--passes",
        action="store_true",
        help="Show upcoming satellite passes for your location"
    )

    parser.add_argument(
        "--lat",
        type=float,
        help="Observer latitude for pass prediction (positive = North)"
    )

    parser.add_argument(
        "--lon",
        type=float,
        help="Observer longitude for pass prediction (positive = East)"
    )

    parser.add_argument(
        "--hours",
        type=int,
        default=24,
        help="Hours ahead to predict passes (default: 24)"
    )

    parser.add_argument(
        "--min-elevation",
        type=float,
        default=10,
        help="Minimum pass elevation in degrees (default: 10)"
    )

    parser.add_argument(
        "--auto-location",
        action="store_true",
        help="Attempt to detect location from IP address for pass prediction"
    )

    # Waterfall display argument
    parser.add_argument(
        "--waterfall",
        action="store_true",
        help="Show real-time waterfall display for the selected satellite frequency"
    )

    args = parser.parse_args()

    # Handle --check mode first (doesn't need output dir or receiver)
    if args.check:
        connected, info = check_rtlsdr_connection()
        print_device_status(connected, info)
        sys.exit(0 if connected else 1)

    # Handle --passes mode (satellite pass prediction)
    if args.passes:
        try:
            from pass_predictor import PassPredictor, get_location_from_ip
        except ImportError:
            print("ERROR: pass_predictor module not found")
            sys.exit(1)

        # Determine location
        lat, lon = None, None
        if args.auto_location:
            print("Detecting location from IP address...")
            lat, lon = get_location_from_ip()
            if lat is None:
                print("ERROR: Could not detect location. Please specify --lat and --lon")
                sys.exit(1)
            print(f"Detected location: {lat:.4f}°N, {lon:.4f}°E")
        elif args.lat is not None and args.lon is not None:
            lat, lon = args.lat, args.lon
        else:
            print("ERROR: Please specify location with --lat and --lon, or use --auto-location")
            sys.exit(1)

        try:
            predictor = PassPredictor(lat, lon)
            predictor.load_tle_data()
            predictor.print_upcoming_passes(
                hours_ahead=args.hours,
                min_elevation=args.min_elevation
            )
        except Exception as e:
            print(f"ERROR: Failed to predict passes: {e}")
            sys.exit(1)

        sys.exit(0)

    # Handle --waterfall mode (real-time spectrum display)
    if args.waterfall:
        try:
            from waterfall import WaterfallDisplay
        except ImportError:
            print("ERROR: waterfall module not found")
            sys.exit(1)

        freq = NOAA_SATELLITES.get(args.satellite, NOAA_SATELLITES["NOAA-19"])
        print(f"Starting waterfall display for {args.satellite} ({freq/1e6:.4f} MHz)")

        try:
            waterfall = WaterfallDisplay(
                center_freq=freq,
                gain=args.gain,
                ppm=args.ppm
            )
            waterfall.start()
        except RuntimeError as e:
            print(f"ERROR: {e}")
            sys.exit(1)
        except KeyboardInterrupt:
            print("\nWaterfall stopped")

        sys.exit(0)

    # Create output directory
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    receiver = NOAAReceiver(
        satellite=args.satellite,
        gain=args.gain,
        ppm_correction=args.ppm,
        use_gpu=not args.no_gpu
    )

    try:
        if args.from_wav:
            # Decode from existing WAV file
            print(f"Loading audio from: {args.from_wav}")
            sample_rate, audio = wavfile.read(args.from_wav)

            # Normalize to float
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32767

            print(f"Loaded {len(audio)} samples at {sample_rate} Hz")

        elif args.scan:
            # Scan mode
            strongest, strengths = scan_satellites(receiver)

            if strongest is None:
                print("Scan failed. Check RTL-SDR connection.")
                return

            response = input(f"\nReceive from {strongest}? (y/n): ")
            if response.lower() != 'y':
                print("Exiting.")
                return

            receiver.satellite = strongest
            receiver.frequency = NOAA_SATELLITES[strongest]
            audio = receiver.receive_signal(args.duration)

        else:
            # Normal reception mode
            if not receiver.initialize_sdr():
                return

            audio = receiver.receive_signal(args.duration)

        if audio is None or len(audio) == 0:
            print("ERROR: No audio data received")
            return

        # Save audio
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_file = output_dir / f"noaa_{timestamp}.wav"
        receiver.save_audio(audio, str(audio_file))

        # Decode APT image
        image = receiver.process_and_decode(audio)

        if image is not None:
            # Generate output filename
            if args.output:
                image_file = args.output
            else:
                image_file = str(output_dir / f"noaa_{timestamp}.png")

            # Visualize and save
            receiver.visualize(
                image,
                save_path=image_file if not args.no_display else None
            )

            print(f"\nImage saved to: {image_file}")
        else:
            print("ERROR: Failed to decode APT image")
            print("The signal may be too weak or corrupted")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")

    finally:
        receiver.close()


if __name__ == "__main__":
    main()
