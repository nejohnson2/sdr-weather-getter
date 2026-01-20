#!/usr/bin/env python3
"""
APT Weather Image Visualizer

Provides visualization and enhancement tools for decoded NOAA APT images.
Includes false color mapping, channel separation, and various enhancements.
"""

import numpy as np
from datetime import datetime
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from matplotlib.gridspec import GridSpec
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("WARNING: matplotlib not installed. Visualization features limited.")

try:
    from PIL import Image, ImageEnhance, ImageFilter
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("WARNING: Pillow not installed. Some features may be unavailable.")


class APTVisualizer:
    """Visualization tools for NOAA APT weather images."""

    def __init__(self):
        """Initialize the visualizer."""
        # Color maps for thermal imagery
        self.thermal_cmap = self._create_thermal_colormap()

    def _create_thermal_colormap(self):
        """Create a custom colormap for thermal imagery."""
        if not MATPLOTLIB_AVAILABLE:
            return None

        # Temperature-like colormap (cold=purple/blue, warm=yellow/red)
        colors = [
            (0.0, '#1a0033'),    # Very cold - dark purple
            (0.15, '#0000ff'),   # Cold - blue
            (0.3, '#00ffff'),    # Cool - cyan
            (0.45, '#00ff00'),   # Mild - green
            (0.6, '#ffff00'),    # Warm - yellow
            (0.75, '#ff8000'),   # Hot - orange
            (0.9, '#ff0000'),    # Very hot - red
            (1.0, '#ffffff'),    # Hottest - white
        ]

        positions = [c[0] for c in colors]
        color_values = [c[1] for c in colors]

        cmap = mcolors.LinearSegmentedColormap.from_list(
            'thermal', list(zip(positions, color_values))
        )
        return cmap

    def display(self, image, satellite_name="NOAA", save_path=None):
        """
        Display the decoded APT image with enhancements.

        Args:
            image: Decoded image array
            satellite_name: Name of the satellite
            save_path: Optional path to save the image
        """
        if image is None or image.size == 0:
            print("ERROR: No image data to display")
            return

        if not MATPLOTLIB_AVAILABLE:
            # Fallback to saving with PIL
            if PIL_AVAILABLE and save_path:
                self._save_with_pil(image, save_path)
            return

        # Create figure with multiple views
        fig = plt.figure(figsize=(16, 12))
        fig.suptitle(
            f'{satellite_name} APT Image - {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
            fontsize=14,
            fontweight='bold'
        )

        gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.2)

        # Main combined image
        ax1 = fig.add_subplot(gs[0:2, :])
        ax1.imshow(image, cmap='gray', aspect='auto')
        ax1.set_title('Full APT Image (Channel A + Channel B)', fontsize=12)
        ax1.set_xlabel('Pixel')
        ax1.set_ylabel('Scan Line')

        # Split channels
        mid = image.shape[1] // 2
        channel_a = image[:, :mid]
        channel_b = image[:, mid:]

        # Channel A (visible/near-IR)
        ax2 = fig.add_subplot(gs[2, 0])
        ax2.imshow(channel_a, cmap='gray', aspect='auto')
        ax2.set_title('Channel A\n(Visible/Near-IR)', fontsize=10)
        ax2.set_xlabel('Pixel')
        ax2.set_ylabel('Line')

        # Channel B (thermal IR)
        ax3 = fig.add_subplot(gs[2, 1])
        ax3.imshow(channel_b, cmap='gray', aspect='auto')
        ax3.set_title('Channel B\n(Thermal IR)', fontsize=10)
        ax3.set_xlabel('Pixel')

        # Channel B with thermal colormap
        ax4 = fig.add_subplot(gs[2, 2])
        im = ax4.imshow(channel_b, cmap=self.thermal_cmap, aspect='auto')
        ax4.set_title('Channel B\n(False Color Thermal)', fontsize=10)
        ax4.set_xlabel('Pixel')
        plt.colorbar(im, ax=ax4, label='Intensity')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Image saved to: {save_path}")

        plt.show()

    def create_composite(self, image, save_path=None):
        """
        Create a false-color composite from the two APT channels.

        Uses Channel A and Channel B to create an RGB composite.

        Args:
            image: Full APT image with both channels
            save_path: Optional path to save the composite

        Returns:
            RGB composite image as numpy array
        """
        if image is None:
            return None

        mid = image.shape[1] // 2
        channel_a = image[:, :mid].astype(np.float32)
        channel_b = image[:, mid:].astype(np.float32)

        # Normalize channels
        channel_a = (channel_a - channel_a.min()) / (channel_a.max() - channel_a.min() + 1e-6)
        channel_b = (channel_b - channel_b.min()) / (channel_b.max() - channel_b.min() + 1e-6)

        # Create RGB composite
        # R: Thermal (inverted for clouds = white)
        # G: Mix of both channels
        # B: Visible channel
        r = 1 - channel_b  # Inverted thermal
        g = (channel_a + channel_b) / 2
        b = channel_a

        # Stack into RGB
        composite = np.stack([r, g, b], axis=-1)
        composite = (composite * 255).astype(np.uint8)

        if save_path and PIL_AVAILABLE:
            img = Image.fromarray(composite)
            img.save(save_path)
            print(f"Composite saved to: {save_path}")

        return composite

    def enhance_image(self, image, contrast=1.5, sharpness=1.2, brightness=1.0):
        """
        Apply image enhancements for better visibility.

        Args:
            image: Input image array
            contrast: Contrast factor (1.0 = no change)
            sharpness: Sharpness factor (1.0 = no change)
            brightness: Brightness factor (1.0 = no change)

        Returns:
            Enhanced image array
        """
        if not PIL_AVAILABLE:
            print("WARNING: Pillow not installed, skipping enhancement")
            return image

        # Convert to PIL Image
        if len(image.shape) == 2:
            pil_img = Image.fromarray(image, mode='L')
        else:
            pil_img = Image.fromarray(image)

        # Apply enhancements
        pil_img = ImageEnhance.Contrast(pil_img).enhance(contrast)
        pil_img = ImageEnhance.Sharpness(pil_img).enhance(sharpness)
        pil_img = ImageEnhance.Brightness(pil_img).enhance(brightness)

        return np.array(pil_img)

    def apply_pseudocolor(self, channel, colormap='thermal', save_path=None):
        """
        Apply pseudocolor to a single channel image.

        Args:
            channel: Single channel image array
            colormap: Colormap name ('thermal', 'jet', 'viridis', etc.)
            save_path: Optional path to save the result

        Returns:
            Pseudocolored RGB image
        """
        if not MATPLOTLIB_AVAILABLE:
            return channel

        # Normalize
        normalized = channel.astype(np.float32)
        normalized = (normalized - normalized.min()) / (normalized.max() - normalized.min() + 1e-6)

        # Apply colormap
        if colormap == 'thermal':
            cmap = self.thermal_cmap
        else:
            cmap = plt.get_cmap(colormap)

        colored = cmap(normalized)
        colored = (colored[:, :, :3] * 255).astype(np.uint8)

        if save_path and PIL_AVAILABLE:
            img = Image.fromarray(colored)
            img.save(save_path)

        return colored

    def display_realtime(self, image, fig=None, ax=None):
        """
        Update display in real-time as image is being received.

        Args:
            image: Current image data
            fig: Matplotlib figure (created if None)
            ax: Matplotlib axis (created if None)

        Returns:
            Tuple of (fig, ax) for subsequent calls
        """
        if not MATPLOTLIB_AVAILABLE:
            return None, None

        if fig is None or ax is None:
            plt.ion()  # Interactive mode
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.set_title('NOAA APT Reception (Live)')

        ax.clear()
        ax.imshow(image, cmap='gray', aspect='auto')
        ax.set_xlabel('Pixel')
        ax.set_ylabel('Scan Line')

        fig.canvas.draw()
        fig.canvas.flush_events()

        return fig, ax

    def create_thumbnail(self, image, size=(400, 300), save_path=None):
        """
        Create a thumbnail of the APT image.

        Args:
            image: Full image array
            size: Thumbnail size (width, height)
            save_path: Path to save thumbnail

        Returns:
            Thumbnail image array
        """
        if not PIL_AVAILABLE:
            return image

        pil_img = Image.fromarray(image)
        pil_img.thumbnail(size, Image.Resampling.LANCZOS)

        if save_path:
            pil_img.save(save_path)

        return np.array(pil_img)

    def _save_with_pil(self, image, save_path):
        """Fallback save method using PIL."""
        if not PIL_AVAILABLE:
            print("ERROR: Cannot save image - Pillow not installed")
            return

        pil_img = Image.fromarray(image)
        pil_img.save(save_path)
        print(f"Image saved to: {save_path}")

    def generate_report(self, image, satellite_name, save_dir=None):
        """
        Generate a complete image report with multiple views.

        Args:
            image: Full APT image
            satellite_name: Name of the satellite
            save_dir: Directory to save report images

        Returns:
            Dictionary with paths to generated images
        """
        if save_dir is None:
            save_dir = Path("output")
        else:
            save_dir = Path(save_dir)

        save_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = f"{satellite_name.lower().replace('-', '')}_{timestamp}"

        report = {}

        # Full image
        full_path = save_dir / f"{prefix}_full.png"
        if PIL_AVAILABLE:
            self._save_with_pil(image, str(full_path))
            report['full'] = str(full_path)

        # Split channels
        mid = image.shape[1] // 2
        channel_a = image[:, :mid]
        channel_b = image[:, mid:]

        # Channel A
        chan_a_path = save_dir / f"{prefix}_channel_a.png"
        if PIL_AVAILABLE:
            self._save_with_pil(channel_a, str(chan_a_path))
            report['channel_a'] = str(chan_a_path)

        # Channel B
        chan_b_path = save_dir / f"{prefix}_channel_b.png"
        if PIL_AVAILABLE:
            self._save_with_pil(channel_b, str(chan_b_path))
            report['channel_b'] = str(chan_b_path)

        # Thermal pseudocolor
        thermal_path = save_dir / f"{prefix}_thermal.png"
        thermal = self.apply_pseudocolor(channel_b, 'thermal', str(thermal_path))
        report['thermal'] = str(thermal_path)

        # Composite
        composite_path = save_dir / f"{prefix}_composite.png"
        self.create_composite(image, str(composite_path))
        report['composite'] = str(composite_path)

        # Enhanced
        enhanced = self.enhance_image(image, contrast=1.5, sharpness=1.3)
        enhanced_path = save_dir / f"{prefix}_enhanced.png"
        if PIL_AVAILABLE:
            self._save_with_pil(enhanced, str(enhanced_path))
            report['enhanced'] = str(enhanced_path)

        print(f"\nReport generated with {len(report)} images in {save_dir}")
        return report


class SignalAnalyzer:
    """Analyze APT signal quality and characteristics."""

    def __init__(self):
        pass

    def analyze_signal(self, audio, sample_rate):
        """
        Analyze the APT signal quality.

        Args:
            audio: Audio samples
            sample_rate: Sample rate in Hz

        Returns:
            Dictionary with signal analysis results
        """
        analysis = {
            'duration_seconds': len(audio) / sample_rate,
            'peak_level': np.max(np.abs(audio)),
            'rms_level': np.sqrt(np.mean(audio ** 2)),
            'noise_floor': np.percentile(np.abs(audio), 10),
            'snr_estimate': 0,
        }

        # Estimate SNR
        signal_level = np.percentile(np.abs(audio), 90)
        noise_level = np.percentile(np.abs(audio), 10)
        if noise_level > 0:
            analysis['snr_estimate'] = 20 * np.log10(signal_level / noise_level)

        return analysis

    def display_spectrum(self, audio, sample_rate, save_path=None):
        """
        Display the frequency spectrum of the signal.

        Args:
            audio: Audio samples
            sample_rate: Sample rate in Hz
            save_path: Optional path to save the plot
        """
        if not MATPLOTLIB_AVAILABLE:
            return

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        # Waveform
        time = np.arange(len(audio)) / sample_rate
        axes[0].plot(time[:min(len(time), sample_rate)],
                     audio[:min(len(audio), sample_rate)])
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel('Amplitude')
        axes[0].set_title('Audio Waveform (first second)')
        axes[0].grid(True, alpha=0.3)

        # Spectrogram
        axes[1].specgram(audio, Fs=sample_rate, NFFT=1024, noverlap=512,
                         cmap='viridis')
        axes[1].set_xlabel('Time (s)')
        axes[1].set_ylabel('Frequency (Hz)')
        axes[1].set_title('Spectrogram')
        axes[1].set_ylim(0, 3000)  # Focus on APT frequency range

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        plt.show()
