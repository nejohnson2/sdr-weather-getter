#!/usr/bin/env python3
"""
APT (Automatic Picture Transmission) Signal Decoder

Decodes NOAA APT signals into weather satellite images.
APT format: 2 lines per second, 4160 samples per line at 4160 Hz carrier.

The APT signal structure per line:
- Sync A (7 cycles of 1040 Hz square wave)
- Space A (47 samples)
- Image A (909 samples) - visible/infrared channel
- Telemetry A (45 samples)
- Sync B (7 cycles of 832 Hz square wave)
- Space B (47 samples)
- Image B (909 samples) - thermal infrared channel
- Telemetry B (45 samples)

Total: 2080 words per channel, 4160 total per line
"""

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter
import warnings

# APT Signal Constants
APT_CARRIER_FREQ = 2400      # Hz - subcarrier frequency
APT_LINE_RATE = 2            # Lines per second
APT_WORDS_PER_LINE = 2080    # Words (pixels) per channel per line
APT_SAMPLE_RATE = 4160       # Samples needed per line for full resolution
SYNC_A_FREQ = 1040           # Hz - Sync A frequency
SYNC_B_FREQ = 832            # Hz - Sync B frequency

# Image dimensions
IMAGE_WIDTH = 2080           # Pixels per line (per channel)
FULL_LINE_WIDTH = 4160       # Both channels combined


class APTDecoder:
    """Decoder for NOAA APT weather satellite signals."""

    def __init__(self):
        """Initialize the APT decoder."""
        self.sync_a_pattern = self._generate_sync_pattern(SYNC_A_FREQ)
        self.sync_b_pattern = self._generate_sync_pattern(SYNC_B_FREQ)

    def _generate_sync_pattern(self, freq, num_cycles=7):
        """
        Generate sync pulse pattern for correlation.

        Args:
            freq: Sync frequency in Hz
            num_cycles: Number of cycles in sync pulse

        Returns:
            Numpy array with sync pattern
        """
        duration = num_cycles / freq
        samples = int(duration * APT_SAMPLE_RATE)
        t = np.linspace(0, duration, samples)
        pattern = np.sign(np.sin(2 * np.pi * freq * t))
        return pattern

    def decode(self, audio, sample_rate):
        """
        Decode APT audio signal into image.

        Args:
            audio: Audio samples (numpy array)
            sample_rate: Sample rate of audio in Hz

        Returns:
            Decoded image as 2D numpy array
        """
        print("  Resampling audio to APT rate...")
        # Resample to APT required sample rate
        apt_audio = self._resample(audio, sample_rate, APT_SAMPLE_RATE * 2)

        print("  Demodulating AM envelope...")
        # AM demodulation - extract envelope
        envelope = self._am_demodulate(apt_audio)

        print("  Extracting image lines...")
        # Extract image lines
        image = self._extract_lines(envelope)

        if image is not None:
            print("  Applying image corrections...")
            # Apply corrections and enhancements
            image = self._correct_image(image)

        return image

    def _resample(self, audio, orig_rate, target_rate):
        """Resample audio to target sample rate."""
        if orig_rate == target_rate:
            return audio

        # Calculate resampling ratio
        ratio = target_rate / orig_rate
        new_length = int(len(audio) * ratio)

        # Use scipy resample
        resampled = signal.resample(audio, new_length)
        return resampled

    def _am_demodulate(self, audio):
        """
        AM demodulation to extract the envelope.

        The APT signal is AM modulated on a 2400 Hz subcarrier.
        """
        # Hilbert transform to get analytic signal
        analytic = signal.hilbert(audio)

        # Envelope is the magnitude
        envelope = np.abs(analytic)

        # Low-pass filter to smooth envelope
        nyq = (APT_SAMPLE_RATE * 2) / 2
        cutoff = APT_SAMPLE_RATE / nyq
        b, a = signal.butter(5, min(cutoff, 0.99), btype='low')

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            envelope = signal.filtfilt(b, a, envelope)

        # Decimate to APT sample rate
        envelope = signal.decimate(envelope, 2)

        # Normalize to 0-255 range
        envelope = envelope - np.min(envelope)
        envelope = (envelope / np.max(envelope) * 255).astype(np.uint8)

        return envelope

    def _extract_lines(self, envelope):
        """
        Extract image lines from demodulated envelope.

        Uses sync pulse detection to align lines.
        """
        samples_per_line = APT_SAMPLE_RATE  # At 4160 Hz, 2 lines/sec
        num_lines = len(envelope) // samples_per_line

        if num_lines < 10:
            print("  WARNING: Not enough data for image extraction")
            return None

        print(f"  Extracting {num_lines} lines...")

        # Try to find sync pulses for line alignment
        sync_positions = self._find_sync_pulses(envelope)

        if len(sync_positions) > 10:
            # Use sync-aligned extraction
            image = self._extract_with_sync(envelope, sync_positions)
        else:
            # Fall back to fixed-width extraction
            print("  Using fixed-width line extraction (no sync detected)")
            image = self._extract_fixed_width(envelope, samples_per_line, num_lines)

        return image

    def _find_sync_pulses(self, envelope):
        """
        Find sync pulse positions using pattern matching.

        Returns list of sample positions where sync pulses were detected.
        """
        # Create a simple sync detection based on level transitions
        # Sync A is 7 cycles at 1040 Hz
        sync_duration = 7 / SYNC_A_FREQ
        sync_samples = int(sync_duration * APT_SAMPLE_RATE)

        # Look for periodic bright-dark patterns
        # Differentiate to find transitions
        diff = np.diff(envelope.astype(np.float32))

        # Threshold for transitions
        threshold = np.std(diff) * 2

        # Find peaks in absolute difference (transitions)
        transitions = np.abs(diff) > threshold

        # Look for regularly spaced transitions (sync pattern)
        sync_positions = []
        min_spacing = int(APT_SAMPLE_RATE * 0.4)  # Min 0.4 seconds between syncs

        # Simple approach: find positions with high local variance (sync pulses)
        window = sync_samples
        for i in range(0, len(envelope) - window, min_spacing):
            local_var = np.var(envelope[i:i+window])
            if local_var > np.var(envelope) * 0.5:
                sync_positions.append(i)

        return sync_positions

    def _extract_with_sync(self, envelope, sync_positions):
        """Extract lines aligned to sync pulses."""
        lines = []
        samples_per_line = APT_SAMPLE_RATE

        for pos in sync_positions:
            if pos + samples_per_line <= len(envelope):
                line = envelope[pos:pos + samples_per_line]
                # Ensure consistent width
                if len(line) == samples_per_line:
                    # Resample to standard width
                    line_resampled = signal.resample(line, FULL_LINE_WIDTH)
                    lines.append(line_resampled)

        if len(lines) < 10:
            return None

        return np.array(lines, dtype=np.uint8)

    def _extract_fixed_width(self, envelope, samples_per_line, num_lines):
        """Extract lines at fixed intervals."""
        lines = []

        for i in range(num_lines):
            start = i * samples_per_line
            end = start + samples_per_line

            if end <= len(envelope):
                line = envelope[start:end]
                # Resample to standard width
                line_resampled = signal.resample(line, FULL_LINE_WIDTH)
                lines.append(line_resampled)

        return np.array(lines, dtype=np.uint8)

    def _correct_image(self, image):
        """
        Apply corrections and enhancements to the decoded image.
        """
        if image is None or image.size == 0:
            return image

        # Remove noise with median filter
        image = median_filter(image, size=3)

        # Histogram equalization for better contrast
        image = self._histogram_equalize(image)

        # Correct for brightness variations
        image = self._correct_brightness(image)

        return image

    def _histogram_equalize(self, image):
        """Apply histogram equalization for contrast enhancement."""
        # Calculate histogram
        hist, bins = np.histogram(image.flatten(), bins=256, range=(0, 255))

        # Calculate CDF
        cdf = hist.cumsum()
        cdf_normalized = cdf * 255 / cdf[-1]

        # Apply equalization
        equalized = np.interp(image.flatten(), bins[:-1], cdf_normalized)
        return equalized.reshape(image.shape).astype(np.uint8)

    def _correct_brightness(self, image):
        """Correct for brightness variations across the image."""
        # Calculate row-wise mean
        row_means = np.mean(image, axis=1, keepdims=True)

        # Target mean
        target_mean = np.mean(image)

        # Correction factor
        correction = target_mean / (row_means + 1e-6)
        correction = np.clip(correction, 0.5, 2.0)

        # Apply correction
        corrected = image * correction
        corrected = np.clip(corrected, 0, 255).astype(np.uint8)

        return corrected

    def split_channels(self, image):
        """
        Split the combined image into Channel A and Channel B.

        Channel A (left half): Usually visible light or near-IR
        Channel B (right half): Usually thermal infrared

        Args:
            image: Full decoded APT image

        Returns:
            Tuple of (channel_a, channel_b) images
        """
        if image is None:
            return None, None

        mid = image.shape[1] // 2
        channel_a = image[:, :mid]
        channel_b = image[:, mid:]

        return channel_a, channel_b

    def extract_telemetry(self, image):
        """
        Extract telemetry data from the image edges.

        The telemetry frames contain calibration data and
        satellite identification information.

        Returns:
            Dictionary with telemetry information
        """
        telemetry = {
            "wedges_a": None,
            "wedges_b": None,
            "space_data": None,
        }

        if image is None:
            return telemetry

        # Telemetry is in the last ~45 pixels of each channel
        # and first ~47 pixels (space/minute markers)
        channel_a, channel_b = self.split_channels(image)

        if channel_a is not None:
            # Extract telemetry wedges (calibration steps)
            telemetry["wedges_a"] = channel_a[:, -45:]
            telemetry["wedges_b"] = channel_b[:, -45:]

        return telemetry
