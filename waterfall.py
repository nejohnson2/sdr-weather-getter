#!/usr/bin/env python3
"""
Real-time Waterfall Display for RTL-SDR

Displays a real-time waterfall (spectrogram) of the RF spectrum,
useful for visualizing satellite signals and finding the optimal frequency.
"""

import numpy as np
import sys
import time
import threading
from collections import deque
from datetime import datetime

try:
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.colors import LinearSegmentedColormap
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("WARNING: matplotlib not installed. Waterfall display unavailable.")

try:
    from rtlsdr import RtlSdr
    RTLSDR_AVAILABLE = True
except ImportError:
    RTLSDR_AVAILABLE = False


# Custom colormaps for waterfall display
WATERFALL_COLORMAPS = {
    'thermal': [
        (0.0, '#000020'),
        (0.2, '#000080'),
        (0.4, '#0080ff'),
        (0.6, '#00ff80'),
        (0.8, '#ffff00'),
        (1.0, '#ff0000'),
    ],
    'green': [
        (0.0, '#000000'),
        (0.3, '#003300'),
        (0.5, '#006600'),
        (0.7, '#00cc00'),
        (1.0, '#00ff00'),
    ],
    'classic': [
        (0.0, '#000000'),
        (0.25, '#0000ff'),
        (0.5, '#00ffff'),
        (0.75, '#ffff00'),
        (1.0, '#ffffff'),
    ],
}


class WaterfallDisplay:
    """Real-time waterfall display for SDR signals."""

    def __init__(self, center_freq, sample_rate=2.048e6, fft_size=1024,
                 history_size=200, gain="auto", ppm=0, colormap='thermal'):
        """
        Initialize the waterfall display.

        Args:
            center_freq: Center frequency in Hz
            sample_rate: Sample rate in Hz
            fft_size: FFT size (determines frequency resolution)
            history_size: Number of FFT rows to display
            gain: RTL-SDR gain setting
            ppm: Frequency correction in PPM
            colormap: Color scheme ('thermal', 'green', 'classic', or matplotlib name)
        """
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError("matplotlib not installed")
        if not RTLSDR_AVAILABLE:
            raise RuntimeError("pyrtlsdr not installed")

        self.center_freq = center_freq
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.history_size = history_size
        self.gain = gain
        self.ppm = ppm

        # Create colormap
        self.cmap = self._create_colormap(colormap)

        # Data storage
        self.waterfall_data = np.zeros((history_size, fft_size))
        self.current_spectrum = np.zeros(fft_size)
        self.peak_hold = np.zeros(fft_size) - 100  # dB floor

        # Frequency axis
        self.freq_axis = np.fft.fftshift(
            np.fft.fftfreq(fft_size, 1/sample_rate)
        ) + center_freq

        # Signal detection
        self.signal_history = deque(maxlen=100)
        self.noise_floor = -50  # Initial estimate

        # Threading
        self.sdr = None
        self.running = False
        self.data_lock = threading.Lock()

        # Display settings
        self.min_db = -60
        self.max_db = 0
        self.auto_scale = True

    def _create_colormap(self, name):
        """Create a matplotlib colormap."""
        if name in WATERFALL_COLORMAPS:
            colors = WATERFALL_COLORMAPS[name]
            positions = [c[0] for c in colors]
            color_values = [c[1] for c in colors]
            return LinearSegmentedColormap.from_list(
                name, list(zip(positions, color_values))
            )
        else:
            try:
                return plt.get_cmap(name)
            except ValueError:
                return plt.get_cmap('viridis')

    def _compute_psd(self, samples):
        """Compute power spectral density from IQ samples."""
        # Apply window function
        window = np.hamming(self.fft_size)

        # Handle samples that aren't exactly fft_size
        if len(samples) < self.fft_size:
            samples = np.pad(samples, (0, self.fft_size - len(samples)))
        elif len(samples) > self.fft_size:
            samples = samples[:self.fft_size]

        # Compute FFT
        windowed = samples * window
        fft_result = np.fft.fftshift(np.fft.fft(windowed))

        # Compute power in dB
        power = np.abs(fft_result) ** 2
        power_db = 10 * np.log10(power + 1e-10)

        return power_db

    def _sdr_thread(self):
        """Background thread for reading SDR samples."""
        try:
            self.sdr = RtlSdr()
            self.sdr.sample_rate = self.sample_rate
            self.sdr.center_freq = self.center_freq
            self.sdr.freq_correction = self.ppm

            if self.gain == "auto":
                self.sdr.gain = "auto"
            else:
                self.sdr.gain = float(self.gain)

            print(f"Waterfall SDR initialized:")
            print(f"  Center freq: {self.center_freq/1e6:.4f} MHz")
            print(f"  Sample rate: {self.sample_rate/1e6:.3f} MHz")
            print(f"  FFT size: {self.fft_size}")

            while self.running:
                # Read samples
                samples = self.sdr.read_samples(self.fft_size * 4)

                # Process multiple FFT windows
                for i in range(0, len(samples) - self.fft_size, self.fft_size):
                    chunk = samples[i:i + self.fft_size]
                    psd = self._compute_psd(chunk)

                    with self.data_lock:
                        # Update current spectrum (with averaging)
                        self.current_spectrum = 0.7 * self.current_spectrum + 0.3 * psd

                        # Update peak hold
                        self.peak_hold = np.maximum(self.peak_hold, psd)

                        # Update waterfall (scroll and add new row)
                        self.waterfall_data = np.roll(self.waterfall_data, -1, axis=0)
                        self.waterfall_data[-1, :] = psd

                        # Update signal detection
                        max_power = np.max(psd)
                        self.signal_history.append(max_power)

                        # Update noise floor estimate
                        if len(self.signal_history) > 10:
                            self.noise_floor = np.percentile(list(self.signal_history), 20)

                time.sleep(0.01)  # Small delay to prevent CPU overload

        except Exception as e:
            print(f"SDR thread error: {e}")
        finally:
            if self.sdr:
                self.sdr.close()

    def start(self):
        """Start the waterfall display."""
        if not MATPLOTLIB_AVAILABLE:
            print("ERROR: matplotlib not available")
            return

        self.running = True

        # Start SDR reading thread
        sdr_thread = threading.Thread(target=self._sdr_thread, daemon=True)
        sdr_thread.start()

        # Give SDR time to initialize
        time.sleep(0.5)

        # Set up matplotlib figure
        plt.ion()
        self.fig, self.axes = plt.subplots(2, 1, figsize=(12, 8),
                                            gridspec_kw={'height_ratios': [1, 2]})
        self.fig.suptitle(f'RTL-SDR Waterfall - {self.center_freq/1e6:.4f} MHz',
                          fontsize=12, fontweight='bold')

        # Spectrum plot (top)
        self.ax_spectrum = self.axes[0]
        self.ax_spectrum.set_xlim(self.freq_axis[0]/1e6, self.freq_axis[-1]/1e6)
        self.ax_spectrum.set_ylim(self.min_db, self.max_db)
        self.ax_spectrum.set_xlabel('Frequency (MHz)')
        self.ax_spectrum.set_ylabel('Power (dB)')
        self.ax_spectrum.set_title('Real-time Spectrum')
        self.ax_spectrum.grid(True, alpha=0.3)

        self.spectrum_line, = self.ax_spectrum.plot(
            self.freq_axis/1e6, self.current_spectrum, 'c-', linewidth=0.8
        )
        self.peak_line, = self.ax_spectrum.plot(
            self.freq_axis/1e6, self.peak_hold, 'r-', linewidth=0.5, alpha=0.5
        )

        # Add center frequency marker
        self.ax_spectrum.axvline(self.center_freq/1e6, color='yellow',
                                  linestyle='--', linewidth=1, alpha=0.5)

        # Waterfall plot (bottom)
        self.ax_waterfall = self.axes[1]
        extent = [self.freq_axis[0]/1e6, self.freq_axis[-1]/1e6,
                  self.history_size, 0]
        self.waterfall_img = self.ax_waterfall.imshow(
            self.waterfall_data, aspect='auto', extent=extent,
            cmap=self.cmap, vmin=self.min_db, vmax=self.max_db
        )
        self.ax_waterfall.set_xlabel('Frequency (MHz)')
        self.ax_waterfall.set_ylabel('Time (samples)')
        self.ax_waterfall.set_title('Waterfall')

        # Add center frequency marker
        self.ax_waterfall.axvline(self.center_freq/1e6, color='white',
                                   linestyle='--', linewidth=1, alpha=0.3)

        # Colorbar
        cbar = self.fig.colorbar(self.waterfall_img, ax=self.ax_waterfall)
        cbar.set_label('Power (dB)')

        # Signal indicator
        self.signal_text = self.fig.text(
            0.02, 0.98, '', fontsize=10, verticalalignment='top',
            fontfamily='monospace', color='white',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.7)
        )

        plt.tight_layout()

        # Animation
        self.ani = animation.FuncAnimation(
            self.fig, self._update_plot, interval=50, blit=False
        )

        # Handle close event
        self.fig.canvas.mpl_connect('close_event', self._on_close)

        plt.show(block=True)

    def _update_plot(self, frame):
        """Update the plot (called by animation)."""
        with self.data_lock:
            spectrum = self.current_spectrum.copy()
            waterfall = self.waterfall_data.copy()
            peak = self.peak_hold.copy()

        # Auto-scale
        if self.auto_scale and len(self.signal_history) > 10:
            data_min = np.percentile(waterfall, 5)
            data_max = np.percentile(waterfall, 99)
            self.min_db = max(-80, data_min - 5)
            self.max_db = min(10, data_max + 5)

        # Update spectrum
        self.spectrum_line.set_ydata(spectrum)
        self.peak_line.set_ydata(peak)
        self.ax_spectrum.set_ylim(self.min_db, self.max_db)

        # Update waterfall
        self.waterfall_img.set_data(waterfall)
        self.waterfall_img.set_clim(self.min_db, self.max_db)

        # Update signal indicator
        current_max = np.max(spectrum)
        signal_strength = current_max - self.noise_floor
        status = "SIGNAL DETECTED" if signal_strength > 10 else "Monitoring..."

        info_text = (
            f"Peak: {current_max:.1f} dB\n"
            f"Noise: {self.noise_floor:.1f} dB\n"
            f"SNR: {signal_strength:.1f} dB\n"
            f"{status}"
        )
        self.signal_text.set_text(info_text)

        return [self.spectrum_line, self.peak_line, self.waterfall_img]

    def _on_close(self, event):
        """Handle window close event."""
        self.stop()

    def stop(self):
        """Stop the waterfall display and release resources."""
        self.running = False
        time.sleep(0.2)  # Give thread time to stop
        plt.close('all')

    def set_frequency(self, freq):
        """Change the center frequency."""
        self.center_freq = freq
        if self.sdr:
            self.sdr.center_freq = freq
        self.freq_axis = np.fft.fftshift(
            np.fft.fftfreq(self.fft_size, 1/self.sample_rate)
        ) + freq

    def reset_peak_hold(self):
        """Reset the peak hold display."""
        with self.data_lock:
            self.peak_hold = np.zeros(self.fft_size) - 100


class SimpleWaterfall:
    """Simplified waterfall for terminal/non-GUI environments."""

    def __init__(self, center_freq, sample_rate=2.048e6, fft_size=512, gain="auto"):
        self.center_freq = center_freq
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.gain = gain

    def run(self, duration=60):
        """Run a simple terminal-based signal monitor."""
        if not RTLSDR_AVAILABLE:
            print("ERROR: pyrtlsdr not available")
            return

        try:
            sdr = RtlSdr()
            sdr.sample_rate = self.sample_rate
            sdr.center_freq = self.center_freq
            if self.gain == "auto":
                sdr.gain = "auto"
            else:
                sdr.gain = float(self.gain)

            print(f"\nMonitoring {self.center_freq/1e6:.4f} MHz")
            print("Signal strength meter (terminal mode)")
            print("-" * 60)

            start_time = time.time()
            while time.time() - start_time < duration:
                samples = sdr.read_samples(self.fft_size)

                # Compute power
                window = np.hamming(len(samples))
                fft_result = np.fft.fft(samples * window)
                power = np.abs(fft_result) ** 2
                power_db = 10 * np.log10(np.mean(power) + 1e-10)
                peak_db = 10 * np.log10(np.max(power) + 1e-10)

                # Simple bar display
                bar_len = int(max(0, min(50, (power_db + 60) * 0.8)))
                bar = '█' * bar_len + '░' * (50 - bar_len)

                print(f"\r[{bar}] {power_db:6.1f} dB (peak: {peak_db:6.1f} dB)", end='')
                time.sleep(0.1)

            print("\n")

        except KeyboardInterrupt:
            print("\n\nStopped by user")
        finally:
            sdr.close()


def main():
    """Command-line interface for the waterfall display."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Real-time Waterfall Display for RTL-SDR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --freq 137.1
  %(prog)s --freq 137.62 --gain 40
  %(prog)s --freq 137.9125 --simple
        """
    )

    parser.add_argument(
        "--freq", "-f", type=float, default=137.1,
        help="Center frequency in MHz (default: 137.1)"
    )
    parser.add_argument(
        "--gain", "-g", default="auto",
        help="RTL-SDR gain in dB or 'auto' (default: auto)"
    )
    parser.add_argument(
        "--ppm", "-p", type=int, default=0,
        help="Frequency correction in PPM (default: 0)"
    )
    parser.add_argument(
        "--fft-size", type=int, default=1024,
        help="FFT size (default: 1024)"
    )
    parser.add_argument(
        "--sample-rate", type=float, default=2.048,
        help="Sample rate in MHz (default: 2.048)"
    )
    parser.add_argument(
        "--colormap", "-c", default="thermal",
        choices=list(WATERFALL_COLORMAPS.keys()) + ['viridis', 'plasma', 'magma'],
        help="Colormap for waterfall (default: thermal)"
    )
    parser.add_argument(
        "--simple", "-s", action="store_true",
        help="Use simple terminal-based display (no GUI)"
    )
    parser.add_argument(
        "--duration", "-d", type=int, default=300,
        help="Duration in seconds for simple mode (default: 300)"
    )

    args = parser.parse_args()

    freq_hz = args.freq * 1e6
    sample_rate_hz = args.sample_rate * 1e6

    if args.simple:
        # Terminal mode
        waterfall = SimpleWaterfall(
            center_freq=freq_hz,
            sample_rate=sample_rate_hz,
            fft_size=args.fft_size,
            gain=args.gain
        )
        waterfall.run(duration=args.duration)
    else:
        # GUI mode
        try:
            waterfall = WaterfallDisplay(
                center_freq=freq_hz,
                sample_rate=sample_rate_hz,
                fft_size=args.fft_size,
                gain=args.gain,
                ppm=args.ppm,
                colormap=args.colormap
            )
            waterfall.start()
        except RuntimeError as e:
            print(f"ERROR: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()
