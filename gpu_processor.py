#!/usr/bin/env python3
"""
GPU-Accelerated Signal Processing for NOAA APT Reception

Uses Apple's MLX library for Metal GPU acceleration on Apple Silicon Macs.
Falls back to NumPy/SciPy if MLX is not available.
"""

import numpy as np
import time

# Try to import MLX for GPU acceleration
try:
    import mlx.core as mx
    MLX_AVAILABLE = True
    print("MLX GPU acceleration available")
except ImportError:
    MLX_AVAILABLE = False
    print("MLX not available, using CPU processing")

# Try to import scipy for CPU fallback
try:
    from scipy import signal as scipy_signal
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


class GPUSignalProcessor:
    """GPU-accelerated signal processing using MLX."""

    def __init__(self, use_gpu=True):
        """
        Initialize the GPU signal processor.

        Args:
            use_gpu: Whether to use GPU acceleration (if available)
        """
        self.use_gpu = use_gpu and MLX_AVAILABLE
        if self.use_gpu:
            print("Using MLX GPU acceleration")
        else:
            print("Using CPU processing")

    def fm_demodulate(self, samples, sample_rate, audio_rate, bandwidth):
        """
        FM demodulate IQ samples to audio.

        Args:
            samples: Complex IQ samples (numpy array)
            sample_rate: Input sample rate in Hz
            audio_rate: Output audio rate in Hz
            bandwidth: Signal bandwidth for filtering in Hz

        Returns:
            Demodulated audio samples as numpy array
        """
        if self.use_gpu:
            return self._fm_demodulate_gpu(samples, sample_rate, audio_rate, bandwidth)
        else:
            return self._fm_demodulate_cpu(samples, sample_rate, audio_rate, bandwidth)

    def _fm_demodulate_gpu(self, samples, sample_rate, audio_rate, bandwidth):
        """GPU-accelerated FM demodulation using MLX."""
        start_time = time.time()

        # Convert to MLX arrays
        # MLX doesn't support complex64 directly, so we split into real/imag
        samples_real = mx.array(np.real(samples).astype(np.float32))
        samples_imag = mx.array(np.imag(samples).astype(np.float32))

        # Apply low-pass filter using FFT (GPU-accelerated)
        n = len(samples_real)

        # FFT of real and imaginary parts
        fft_real = mx.fft.fft(samples_real)
        fft_imag = mx.fft.fft(samples_imag)

        # Create frequency mask for low-pass filter
        freqs = mx.arange(n) / n * sample_rate
        # Shift frequencies to center
        freqs = mx.where(freqs > sample_rate / 2, freqs - sample_rate, freqs)

        # Low-pass filter mask
        cutoff = bandwidth
        mask = mx.abs(freqs) < cutoff
        mask = mask.astype(mx.float32)

        # Apply filter in frequency domain
        fft_real_filtered = fft_real * mask
        fft_imag_filtered = fft_imag * mask

        # Inverse FFT
        filtered_real = mx.fft.ifft(fft_real_filtered).real
        filtered_imag = mx.fft.ifft(fft_imag_filtered).real

        # FM demodulation: phase difference between consecutive samples
        # angle(s[n] * conj(s[n-1])) = angle difference
        # For complex: angle = atan2(imag, real)

        # Compute s[n] * conj(s[n-1])
        # (a + bi) * (c - di) = (ac + bd) + (bc - ad)i
        real_n = filtered_real[1:]
        imag_n = filtered_imag[1:]
        real_n1 = filtered_real[:-1]
        imag_n1 = filtered_imag[:-1]

        prod_real = real_n * real_n1 + imag_n * imag_n1
        prod_imag = imag_n * real_n1 - real_n * imag_n1

        # Compute angle using arctan2
        demod = mx.arctan2(prod_imag, prod_real)

        # Decimate to audio rate
        decimation = int(sample_rate / audio_rate)

        # Simple decimation by taking every nth sample
        # For better quality, we should apply anti-aliasing filter first
        indices = mx.arange(0, len(demod), decimation)
        audio = demod[indices.astype(mx.int32)]

        # Normalize
        audio_max = mx.max(mx.abs(audio))
        audio = audio / (audio_max + 1e-10)

        # Convert back to numpy
        audio_np = np.array(audio)

        elapsed = time.time() - start_time
        print(f"GPU FM demodulation completed in {elapsed:.3f}s")

        return audio_np

    def _fm_demodulate_cpu(self, samples, sample_rate, audio_rate, bandwidth):
        """CPU-based FM demodulation (fallback)."""
        start_time = time.time()

        # Apply low-pass filter
        nyq = sample_rate / 2
        cutoff = bandwidth / nyq
        b, a = scipy_signal.butter(5, min(cutoff, 0.99), btype='low')
        filtered = scipy_signal.filtfilt(b, a, samples)

        # FM demodulation
        demod = np.angle(filtered[1:] * np.conj(filtered[:-1]))

        # Decimate to audio rate
        decimation = int(sample_rate / audio_rate)
        audio = scipy_signal.decimate(demod, decimation)

        # Normalize
        audio = audio / np.max(np.abs(audio))

        elapsed = time.time() - start_time
        print(f"CPU FM demodulation completed in {elapsed:.3f}s")

        return audio

    def am_demodulate(self, audio, sample_rate, target_rate):
        """
        AM demodulation (envelope detection) for APT signal.

        Args:
            audio: FM-demodulated audio samples
            sample_rate: Input sample rate
            target_rate: Target sample rate for APT

        Returns:
            AM-demodulated signal
        """
        if self.use_gpu:
            return self._am_demodulate_gpu(audio, sample_rate, target_rate)
        else:
            return self._am_demodulate_cpu(audio, sample_rate, target_rate)

    def _am_demodulate_gpu(self, audio, sample_rate, target_rate):
        """GPU-accelerated AM demodulation."""
        start_time = time.time()

        # Convert to MLX
        audio_mx = mx.array(audio.astype(np.float32))

        # Hilbert transform using FFT
        n = len(audio_mx)
        fft = mx.fft.fft(audio_mx)

        # Create Hilbert filter
        h = mx.zeros(n)
        if n % 2 == 0:
            h = mx.array([1] + [2] * (n // 2 - 1) + [1] + [0] * (n // 2 - 1))
        else:
            h = mx.array([1] + [2] * ((n - 1) // 2) + [0] * ((n - 1) // 2))

        # Apply Hilbert filter
        analytic_fft = fft * h
        analytic = mx.fft.ifft(analytic_fft)

        # Envelope is magnitude of analytic signal
        # Since we only have real part properly, approximate with abs
        envelope = mx.abs(analytic.real)

        # Low-pass filter and resample
        # Simple moving average for smoothing
        window_size = max(1, int(sample_rate / target_rate / 2))
        if window_size > 1:
            # Cumulative sum for moving average
            cumsum = mx.cumsum(envelope)
            envelope_smooth = (cumsum[window_size:] - cumsum[:-window_size]) / window_size
        else:
            envelope_smooth = envelope

        # Decimate
        decimation = max(1, int(sample_rate / target_rate))
        indices = mx.arange(0, len(envelope_smooth), decimation)
        resampled = envelope_smooth[indices.astype(mx.int32)]

        # Normalize to 0-255
        min_val = mx.min(resampled)
        max_val = mx.max(resampled)
        normalized = (resampled - min_val) / (max_val - min_val + 1e-10) * 255

        result = np.array(normalized).astype(np.uint8)

        elapsed = time.time() - start_time
        print(f"GPU AM demodulation completed in {elapsed:.3f}s")

        return result

    def _am_demodulate_cpu(self, audio, sample_rate, target_rate):
        """CPU-based AM demodulation."""
        start_time = time.time()

        from scipy.signal import hilbert, decimate

        # Hilbert transform for envelope detection
        analytic = hilbert(audio)
        envelope = np.abs(analytic)

        # Low-pass filter
        nyq = sample_rate / 2
        cutoff = target_rate / nyq
        b, a = scipy_signal.butter(5, min(cutoff, 0.99), btype='low')
        envelope = scipy_signal.filtfilt(b, a, envelope)

        # Decimate
        decimation = max(1, int(sample_rate / target_rate))
        resampled = decimate(envelope, decimation)

        # Normalize to 0-255
        resampled = resampled - np.min(resampled)
        resampled = (resampled / np.max(resampled) * 255).astype(np.uint8)

        elapsed = time.time() - start_time
        print(f"CPU AM demodulation completed in {elapsed:.3f}s")

        return resampled

    def compute_fft(self, samples, fft_size=1024):
        """
        Compute FFT for spectrum analysis.

        Args:
            samples: Input samples
            fft_size: FFT size

        Returns:
            Power spectrum in dB
        """
        if self.use_gpu:
            return self._compute_fft_gpu(samples, fft_size)
        else:
            return self._compute_fft_cpu(samples, fft_size)

    def _compute_fft_gpu(self, samples, fft_size):
        """GPU-accelerated FFT."""
        # Ensure we have enough samples
        if len(samples) < fft_size:
            samples = np.pad(samples, (0, fft_size - len(samples)))
        else:
            samples = samples[:fft_size]

        # Apply window
        window = np.hamming(fft_size).astype(np.float32)

        # Convert to MLX
        samples_mx = mx.array(np.real(samples).astype(np.float32))
        window_mx = mx.array(window)

        # Apply window
        windowed = samples_mx * window_mx

        # Compute FFT
        fft_result = mx.fft.fft(windowed)

        # Compute power
        power = mx.abs(fft_result) ** 2

        # Convert to dB
        power_db = 10 * mx.log10(power + 1e-10)

        # Shift to center
        power_db_np = np.array(power_db)
        power_db_np = np.fft.fftshift(power_db_np)

        return power_db_np

    def _compute_fft_cpu(self, samples, fft_size):
        """CPU-based FFT."""
        if len(samples) < fft_size:
            samples = np.pad(samples, (0, fft_size - len(samples)))
        else:
            samples = samples[:fft_size]

        window = np.hamming(fft_size)
        windowed = samples * window
        fft_result = np.fft.fftshift(np.fft.fft(windowed))
        power = np.abs(fft_result) ** 2
        power_db = 10 * np.log10(power + 1e-10)

        return power_db

    def batch_process_fft(self, samples, fft_size=1024, overlap=0.5):
        """
        Process multiple FFT windows in parallel on GPU.

        Args:
            samples: Input samples
            fft_size: FFT size
            overlap: Overlap ratio between windows

        Returns:
            2D array of power spectra (waterfall data)
        """
        hop = int(fft_size * (1 - overlap))
        num_windows = (len(samples) - fft_size) // hop + 1

        if num_windows <= 0:
            return self.compute_fft(samples, fft_size).reshape(1, -1)

        if self.use_gpu:
            return self._batch_fft_gpu(samples, fft_size, hop, num_windows)
        else:
            return self._batch_fft_cpu(samples, fft_size, hop, num_windows)

    def _batch_fft_gpu(self, samples, fft_size, hop, num_windows):
        """GPU-accelerated batch FFT."""
        start_time = time.time()

        # Create window
        window = mx.array(np.hamming(fft_size).astype(np.float32))

        # Extract windows
        windows = []
        for i in range(num_windows):
            start = i * hop
            chunk = samples[start:start + fft_size]
            if len(chunk) < fft_size:
                chunk = np.pad(chunk, (0, fft_size - len(chunk)))
            windows.append(np.real(chunk).astype(np.float32))

        # Stack into batch
        batch = mx.array(np.stack(windows))

        # Apply window to all
        batch = batch * window

        # Batch FFT (process each row)
        # MLX doesn't have batched FFT, so we loop
        results = []
        for i in range(num_windows):
            fft_result = mx.fft.fft(batch[i])
            power = mx.abs(fft_result) ** 2
            power_db = 10 * mx.log10(power + 1e-10)
            results.append(np.array(power_db))

        # Stack and shift
        waterfall = np.stack(results)
        waterfall = np.fft.fftshift(waterfall, axes=1)

        elapsed = time.time() - start_time
        print(f"GPU batch FFT ({num_windows} windows) completed in {elapsed:.3f}s")

        return waterfall

    def _batch_fft_cpu(self, samples, fft_size, hop, num_windows):
        """CPU-based batch FFT."""
        start_time = time.time()

        window = np.hamming(fft_size)
        waterfall = np.zeros((num_windows, fft_size))

        for i in range(num_windows):
            start = i * hop
            chunk = samples[start:start + fft_size]
            if len(chunk) < fft_size:
                chunk = np.pad(chunk, (0, fft_size - len(chunk)))

            windowed = np.real(chunk) * window
            fft_result = np.fft.fftshift(np.fft.fft(windowed))
            power = np.abs(fft_result) ** 2
            waterfall[i] = 10 * np.log10(power + 1e-10)

        elapsed = time.time() - start_time
        print(f"CPU batch FFT ({num_windows} windows) completed in {elapsed:.3f}s")

        return waterfall


def benchmark_gpu_vs_cpu(samples=None, duration=10.0, sample_rate=1.024e6):
    """
    Benchmark GPU vs CPU processing speed.

    Args:
        samples: Optional samples to use (generates random if None)
        duration: Duration of test signal in seconds
        sample_rate: Sample rate
    """
    if samples is None:
        # Generate test signal
        num_samples = int(duration * sample_rate)
        print(f"Generating {num_samples:,} test samples...")
        t = np.arange(num_samples) / sample_rate
        # Simulated FM signal
        carrier = np.exp(2j * np.pi * 50000 * t)
        noise = (np.random.randn(num_samples) + 1j * np.random.randn(num_samples)) * 0.1
        samples = carrier + noise

    print(f"\nBenchmarking with {len(samples):,} samples ({len(samples)/sample_rate:.1f} seconds)")
    print("=" * 50)

    # CPU benchmark
    cpu_processor = GPUSignalProcessor(use_gpu=False)
    cpu_start = time.time()
    cpu_result = cpu_processor.fm_demodulate(samples, sample_rate, 11025, 34000)
    cpu_time = time.time() - cpu_start

    # GPU benchmark
    if MLX_AVAILABLE:
        gpu_processor = GPUSignalProcessor(use_gpu=True)
        gpu_start = time.time()
        gpu_result = gpu_processor.fm_demodulate(samples, sample_rate, 11025, 34000)
        gpu_time = time.time() - gpu_start

        print("\n" + "=" * 50)
        print(f"CPU time: {cpu_time:.3f}s")
        print(f"GPU time: {gpu_time:.3f}s")
        print(f"Speedup:  {cpu_time/gpu_time:.2f}x")
    else:
        print("\n" + "=" * 50)
        print(f"CPU time: {cpu_time:.3f}s")
        print("GPU (MLX) not available for comparison")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GPU Signal Processing Benchmark")
    parser.add_argument("--duration", "-d", type=float, default=10.0,
                        help="Test duration in seconds (default: 10)")
    parser.add_argument("--sample-rate", "-r", type=float, default=1.024e6,
                        help="Sample rate in Hz (default: 1.024 MHz)")

    args = parser.parse_args()

    benchmark_gpu_vs_cpu(duration=args.duration, sample_rate=args.sample_rate)
