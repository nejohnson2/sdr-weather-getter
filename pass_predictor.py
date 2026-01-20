#!/usr/bin/env python3
"""
NOAA Satellite Pass Predictor

Predicts upcoming passes of NOAA weather satellites for a given location.
Uses TLE (Two-Line Element) data from Celestrak to calculate pass times.
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json

# Try to get local timezone
try:
    from zoneinfo import ZoneInfo
    ZONEINFO_AVAILABLE = True
except ImportError:
    ZONEINFO_AVAILABLE = False


def get_local_timezone():
    """Get the local timezone."""
    if ZONEINFO_AVAILABLE:
        try:
            # Try to get system timezone
            import time
            if time.daylight:
                offset = -time.altzone
            else:
                offset = -time.timezone
            # Convert offset to hours
            hours = offset // 3600
            # Common US timezone mapping
            tz_map = {
                -5: "America/New_York",      # EST/EDT
                -6: "America/Chicago",        # CST/CDT
                -7: "America/Denver",         # MST/MDT
                -8: "America/Los_Angeles",    # PST/PDT
            }
            tz_name = tz_map.get(hours)
            if tz_name:
                return ZoneInfo(tz_name)
        except Exception:
            pass
    return None


def utc_to_local(utc_dt):
    """Convert UTC datetime to local time."""
    local_tz = get_local_timezone()
    if local_tz and ZONEINFO_AVAILABLE:
        # Make UTC datetime timezone-aware
        utc_aware = utc_dt.replace(tzinfo=timezone.utc)
        return utc_aware.astimezone(local_tz)
    else:
        # Fallback: use system's local time offset
        import time
        if time.daylight:
            offset = timedelta(seconds=-time.altzone)
        else:
            offset = timedelta(seconds=-time.timezone)
        return utc_dt + offset


def get_timezone_abbrev():
    """Get the local timezone abbreviation (e.g., 'EST', 'PST')."""
    import time
    if time.daylight:
        return time.tzname[1]  # Daylight saving time name
    else:
        return time.tzname[0]  # Standard time name

try:
    from skyfield.api import load, wgs84, EarthSatellite
    from skyfield.api import N, S, E, W
    SKYFIELD_AVAILABLE = True
except ImportError:
    SKYFIELD_AVAILABLE = False
    print("WARNING: skyfield not installed. Pass prediction unavailable.")
    print("Install with: pip install skyfield")

import numpy as np

# NOAA satellite NORAD IDs
NOAA_NORAD_IDS = {
    "NOAA-15": 25338,
    "NOAA-18": 28654,
    "NOAA-19": 33591,
}

# TLE source URL - use "noaa" group which includes NOAA 15, 18, 19
TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=noaa&FORMAT=tle"
TLE_CACHE_FILE = Path("tle_cache.txt")
TLE_CACHE_MAX_AGE_HOURS = 24


class SatellitePass:
    """Represents a single satellite pass over a location."""

    def __init__(self, satellite_name, rise_time, culmination_time, set_time,
                 rise_azimuth, max_elevation, set_azimuth):
        self.satellite = satellite_name
        self.rise_time = rise_time
        self.culmination_time = culmination_time
        self.set_time = set_time
        self.rise_azimuth = rise_azimuth
        self.max_elevation = max_elevation
        self.set_azimuth = set_azimuth

    @property
    def duration(self):
        """Pass duration in seconds."""
        return (self.set_time - self.rise_time).total_seconds()

    @property
    def duration_str(self):
        """Pass duration as MM:SS string."""
        total_seconds = int(self.duration)
        minutes = total_seconds // 60
        seconds = total_seconds % 60
        return f"{minutes}:{seconds:02d}"

    def __repr__(self):
        return (f"Pass({self.satellite}, "
                f"rise={self.rise_time.strftime('%H:%M:%S')}, "
                f"max_el={self.max_elevation:.1f}°)")

    def to_dict(self):
        """Convert to dictionary for JSON serialization."""
        return {
            "satellite": self.satellite,
            "rise_time": self.rise_time.isoformat(),
            "culmination_time": self.culmination_time.isoformat(),
            "set_time": self.set_time.isoformat(),
            "rise_azimuth": self.rise_azimuth,
            "max_elevation": self.max_elevation,
            "set_azimuth": self.set_azimuth,
            "duration_seconds": self.duration,
        }


class PassPredictor:
    """Predicts satellite passes for NOAA weather satellites."""

    def __init__(self, latitude, longitude, elevation=0):
        """
        Initialize the pass predictor.

        Args:
            latitude: Observer latitude in degrees (positive = North)
            longitude: Observer longitude in degrees (positive = East)
            elevation: Observer elevation in meters above sea level
        """
        if not SKYFIELD_AVAILABLE:
            raise RuntimeError("skyfield library not installed")

        self.latitude = latitude
        self.longitude = longitude
        self.elevation = elevation

        # Load timescale
        self.ts = load.timescale()

        # Create observer location
        self.observer = wgs84.latlon(latitude, longitude, elevation_m=elevation)

        # Satellite data (loaded on demand)
        self.satellites = {}
        self._tle_loaded = False

    def load_tle_data(self, force_refresh=False):
        """
        Load TLE data for NOAA satellites.

        Args:
            force_refresh: Force download even if cache is fresh
        """
        tle_lines = None

        # Check cache first
        if not force_refresh and TLE_CACHE_FILE.exists():
            cache_age = datetime.now().timestamp() - TLE_CACHE_FILE.stat().st_mtime
            if cache_age < TLE_CACHE_MAX_AGE_HOURS * 3600:
                print("Loading TLE data from cache...")
                tle_lines = TLE_CACHE_FILE.read_text().strip().split('\n')

        # Download if needed
        if tle_lines is None:
            print("Downloading TLE data from Celestrak...")
            try:
                import urllib.request
                with urllib.request.urlopen(TLE_URL, timeout=10) as response:
                    tle_text = response.read().decode('utf-8')
                    tle_lines = tle_text.strip().split('\n')

                # Cache the data
                TLE_CACHE_FILE.write_text(tle_text)
                print("TLE data cached successfully")

            except Exception as e:
                print(f"WARNING: Failed to download TLE data: {e}")
                if TLE_CACHE_FILE.exists():
                    print("Using stale cache...")
                    tle_lines = TLE_CACHE_FILE.read_text().strip().split('\n')
                else:
                    raise RuntimeError("No TLE data available")

        # Parse TLE data for our satellites
        self._parse_tle(tle_lines)
        self._tle_loaded = True

    def _parse_tle(self, tle_lines):
        """Parse TLE lines and create satellite objects."""
        i = 0
        while i < len(tle_lines) - 2:
            name = tle_lines[i].strip()
            line1 = tle_lines[i + 1].strip()
            line2 = tle_lines[i + 2].strip()

            # Check if this is a NOAA satellite we care about
            for sat_name in NOAA_NORAD_IDS.keys():
                if sat_name.replace("-", " ") in name.upper() or sat_name in name.upper():
                    try:
                        sat = EarthSatellite(line1, line2, name, self.ts)
                        self.satellites[sat_name] = sat
                        print(f"  Loaded TLE for {sat_name}")
                    except Exception as e:
                        print(f"  WARNING: Failed to parse TLE for {sat_name}: {e}")
                    break

            i += 3

    def predict_passes(self, satellite_name=None, hours_ahead=24, min_elevation=10):
        """
        Predict upcoming satellite passes.

        Args:
            satellite_name: Specific satellite or None for all
            hours_ahead: How many hours to look ahead
            min_elevation: Minimum peak elevation to include (degrees)

        Returns:
            List of SatellitePass objects sorted by rise time
        """
        if not self._tle_loaded:
            self.load_tle_data()

        passes = []
        now = datetime.utcnow()
        t0 = self.ts.utc(now.year, now.month, now.day, now.hour, now.minute, now.second)
        t1 = self.ts.utc(now.year, now.month, now.day, now.hour + hours_ahead,
                         now.minute, now.second)

        satellites_to_check = {}
        if satellite_name:
            if satellite_name in self.satellites:
                satellites_to_check[satellite_name] = self.satellites[satellite_name]
        else:
            satellites_to_check = self.satellites

        for sat_name, satellite in satellites_to_check.items():
            try:
                # Find events (rise, culminate, set)
                t, events = satellite.find_events(self.observer, t0, t1,
                                                   altitude_degrees=min_elevation)

                # Process events into passes
                rise_time = None
                rise_az = None

                for ti, event in zip(t, events):
                    if event == 0:  # Rise
                        rise_time = ti.utc_datetime()
                        # Calculate azimuth at rise
                        diff = satellite - self.observer
                        topocentric = diff.at(ti)
                        alt, az, _ = topocentric.altaz()
                        rise_az = az.degrees

                    elif event == 1:  # Culmination
                        if rise_time is not None:
                            culm_time = ti.utc_datetime()
                            diff = satellite - self.observer
                            topocentric = diff.at(ti)
                            alt, az, _ = topocentric.altaz()
                            max_el = alt.degrees

                    elif event == 2:  # Set
                        if rise_time is not None:
                            set_time = ti.utc_datetime()
                            diff = satellite - self.observer
                            topocentric = diff.at(ti)
                            alt, az, _ = topocentric.altaz()
                            set_az = az.degrees

                            # Create pass object
                            sat_pass = SatellitePass(
                                satellite_name=sat_name,
                                rise_time=rise_time,
                                culmination_time=culm_time,
                                set_time=set_time,
                                rise_azimuth=rise_az,
                                max_elevation=max_el,
                                set_azimuth=set_az
                            )
                            passes.append(sat_pass)

                            # Reset for next pass
                            rise_time = None

            except Exception as e:
                print(f"WARNING: Error predicting passes for {sat_name}: {e}")

        # Sort by rise time
        passes.sort(key=lambda p: p.rise_time)
        return passes

    def get_next_pass(self, satellite_name=None, min_elevation=10):
        """
        Get the next upcoming pass.

        Args:
            satellite_name: Specific satellite or None for any
            min_elevation: Minimum peak elevation

        Returns:
            SatellitePass object or None
        """
        passes = self.predict_passes(satellite_name, hours_ahead=48,
                                      min_elevation=min_elevation)
        return passes[0] if passes else None

    def get_current_position(self, satellite_name):
        """
        Get current position of a satellite.

        Args:
            satellite_name: Name of the satellite

        Returns:
            Dictionary with azimuth, elevation, range, and visibility
        """
        if not self._tle_loaded:
            self.load_tle_data()

        if satellite_name not in self.satellites:
            return None

        satellite = self.satellites[satellite_name]
        now = datetime.utcnow()
        t = self.ts.utc(now.year, now.month, now.day, now.hour, now.minute, now.second)

        diff = satellite - self.observer
        topocentric = diff.at(t)
        alt, az, distance = topocentric.altaz()

        return {
            "satellite": satellite_name,
            "azimuth": az.degrees,
            "elevation": alt.degrees,
            "range_km": distance.km,
            "visible": alt.degrees > 0,
            "timestamp": now.isoformat(),
        }

    def print_upcoming_passes(self, hours_ahead=24, min_elevation=10):
        """Print a formatted table of upcoming passes."""
        passes = self.predict_passes(hours_ahead=hours_ahead, min_elevation=min_elevation)

        if not passes:
            print(f"\nNo passes above {min_elevation}° in the next {hours_ahead} hours")
            return

        tz_abbrev = get_timezone_abbrev()

        print(f"\n{'=' * 75}")
        print(f"Upcoming NOAA Satellite Passes (next {hours_ahead} hours)")
        print(f"Location: {self.latitude:.4f}°N, {self.longitude:.4f}°E")
        print(f"Minimum elevation: {min_elevation}°")
        print(f"{'=' * 75}")
        print(f"{'Satellite':<10} {'Date':<12} {'Rise':<8} {'Max El':<8} {'Set':<8} {'Duration':<8} {'Az':<12}")
        print(f"{'-' * 75}")

        for p in passes:
            # Convert UTC to local time for display
            rise_local = utc_to_local(p.rise_time)
            set_local = utc_to_local(p.set_time)

            rise_str = rise_local.strftime("%H:%M:%S")
            set_str = set_local.strftime("%H:%M:%S")
            date_str = rise_local.strftime("%Y-%m-%d")
            az_str = f"{p.rise_azimuth:.0f}°->{p.set_azimuth:.0f}°"

            quality = "***" if p.max_elevation > 60 else "**" if p.max_elevation > 30 else "*"

            print(f"{p.satellite:<10} {date_str:<12} {rise_str:<8} "
                  f"{p.max_elevation:>5.1f}°{quality:<2} {set_str:<8} "
                  f"{p.duration_str:<8} {az_str:<12}")

        print(f"{'=' * 75}")
        print("Quality: *** = Excellent (>60°), ** = Good (>30°), * = Fair")
        print(f"Times shown in {tz_abbrev}\n")


def get_location_from_ip():
    """
    Attempt to get approximate location from IP address.

    Returns:
        Tuple of (latitude, longitude) or None
    """
    try:
        import urllib.request
        import json

        with urllib.request.urlopen("https://ipapi.co/json/", timeout=5) as response:
            data = json.loads(response.read().decode())
            return data.get("latitude"), data.get("longitude")
    except Exception:
        return None, None


def main():
    """Command-line interface for pass prediction."""
    import argparse

    parser = argparse.ArgumentParser(
        description="NOAA Satellite Pass Predictor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --lat 40.7128 --lon -74.0060
  %(prog)s --lat 51.5074 --lon -0.1278 --hours 48
  %(prog)s --auto-location
        """
    )

    parser.add_argument(
        "--lat", type=float,
        help="Observer latitude (positive = North)"
    )
    parser.add_argument(
        "--lon", type=float,
        help="Observer longitude (positive = East)"
    )
    parser.add_argument(
        "--elevation", type=float, default=0,
        help="Observer elevation in meters (default: 0)"
    )
    parser.add_argument(
        "--hours", type=int, default=24,
        help="Hours to look ahead (default: 24)"
    )
    parser.add_argument(
        "--min-elevation", type=float, default=10,
        help="Minimum pass elevation in degrees (default: 10)"
    )
    parser.add_argument(
        "--satellite", "-s",
        choices=["NOAA-15", "NOAA-18", "NOAA-19"],
        help="Specific satellite to track"
    )
    parser.add_argument(
        "--auto-location",
        action="store_true",
        help="Attempt to detect location from IP address"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output in JSON format"
    )
    parser.add_argument(
        "--refresh-tle",
        action="store_true",
        help="Force refresh of TLE data"
    )

    args = parser.parse_args()

    # Determine location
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

    # Create predictor
    try:
        predictor = PassPredictor(lat, lon, args.elevation)
        predictor.load_tle_data(force_refresh=args.refresh_tle)
    except Exception as e:
        print(f"ERROR: Failed to initialize predictor: {e}")
        sys.exit(1)

    # Get passes
    passes = predictor.predict_passes(
        satellite_name=args.satellite,
        hours_ahead=args.hours,
        min_elevation=args.min_elevation
    )

    if args.json:
        # JSON output
        output = {
            "location": {
                "latitude": lat,
                "longitude": lon,
                "elevation": args.elevation,
            },
            "parameters": {
                "hours_ahead": args.hours,
                "min_elevation": args.min_elevation,
            },
            "passes": [p.to_dict() for p in passes],
        }
        print(json.dumps(output, indent=2))
    else:
        # Human-readable output
        predictor.print_upcoming_passes(args.hours, args.min_elevation)


if __name__ == "__main__":
    main()
