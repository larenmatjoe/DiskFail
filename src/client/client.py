#!/usr/bin/env python3
"""
SMART Disk Monitor - Extract disk health data using smartctl tool
Outputs disk health parameters in JSON format for machine learning pipeline
"""

import subprocess
import json
import sys
import os
import socket
import re
from datetime import datetime
from typing import Dict, List, Optional, Union

NodeName = "Node3"

class SmartDiskMonitor:
    """Monitor disk health using smartctl and extract relevant parameters."""

    def __init__(self):
        self.smartctl_path = self._find_smartctl()

    def _find_smartctl(self) -> str:
        """Find smartctl executable path."""
        possible_paths = [
            '/usr/sbin/smartctl',
            '/usr/local/sbin/smartctl',
            '/sbin/smartctl',
            'smartctl'  # In PATH
        ]

        for path in possible_paths:
            try:
                subprocess.run([path, '--version'],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL,
                             check=True)
                return path
            except (subprocess.CalledProcessError, FileNotFoundError):
                continue

        raise FileNotFoundError("smartctl not found. Please install smartmontools package.")

    def get_disk_list(self) -> List[str]:
        """Get list of available disk devices."""
        try:
            result = subprocess.run([self.smartctl_path, '--scan'],
                                  capture_output=True, text=True, check=True)

            disks = []
            for line in result.stdout.strip().split('\n'):
                if line.strip():
                    # Extract device path (first part before space)
                    device = line.split()[0]
                    disks.append(device)

            return disks
        except subprocess.CalledProcessError as e:
            print(f"Error scanning for disks: {e}")
            return []

    def _run_smartctl(self, device: str, options: List[str]) -> Optional[str]:
        """Run smartctl command and return output."""
        try:
            cmd = [self.smartctl_path] + options + [device]
            result = subprocess.run(cmd, capture_output=True, text=True)

            # smartctl returns non-zero exit codes for some normal conditions
            # We only care about actual command failures
            if result.returncode >= 8:  # Bit 3 set indicates command failure
                print(f"Warning: smartctl command failed for {device}")
                return None

            return result.stdout
        except subprocess.CalledProcessError as e:
            print(f"Error running smartctl on {device}: {e}")
            return None

    def _parse_nvme_smart_data(self, smart_output: str) -> Dict[str, Union[int, float]]:
        """Parse NVMe SMART data from smartctl output."""
        data = {
            'NodeName': NodeName,
            'Critical_Warning': 0,
            'Temperature_Celsius': 0,
            'Available_Spare_Percent': 0,
            'Available_Spare_Threshold_Percent': 0,
            'Percentage_Used': 0,
            'Data_Units_Read_TB': 0.0,
            'Data_Units_Written_TB': 0.0,
            'Host_Read_Commands': 0,
            'Host_Write_Commands': 0,
            'Controller_Busy_Time_Minutes': 0,
            'Power_Cycles': 0,
            'Power_On_Hours': 0,
            'Unsafe_Shutdowns': 0,
            'Media_Data_Integrity_Errors': 0,
            'Error_Information_Log_Entries': 0,
            'Warning_Comp_Temperature_Time_Minutes': 0,
            'Critical_Comp_Temperature_Time_Minutes': 0
        }

        lines = smart_output.split('\n')

        for line in lines:
            line = line.strip()

            # Critical Warning
            if 'Critical Warning:' in line:
                match = re.search(r'Critical Warning:\s*0x([0-9a-fA-F]+)', line)
                if match:
                    data['Critical_Warning'] = int(match.group(1), 16)

            # Temperature
            elif 'Temperature:' in line:
                match = re.search(r'Temperature:\s*(\d+)', line)
                if match:
                    data['Temperature_Celsius'] = int(match.group(1))

            # Available Spare
            elif 'Available Spare:' in line:
                match = re.search(r'Available Spare:\s*(\d+)%', line)
                if match:
                    data['Available_Spare_Percent'] = int(match.group(1))

            # Available Spare Threshold
            elif 'Available Spare Threshold:' in line:
                match = re.search(r'Available Spare Threshold:\s*(\d+)%', line)
                if match:
                    data['Available_Spare_Threshold_Percent'] = int(match.group(1))

            # Percentage Used
            elif 'Percentage Used:' in line:
                match = re.search(r'Percentage Used:\s*(\d+)%', line)
                if match:
                    data['Percentage_Used'] = int(match.group(1))

            # Data Units Read
            elif 'Data Units Read:' in line:
                match = re.search(r'Data Units Read:\s*([\d,]+)', line)
                if match:
                    # Convert to TB (each unit is typically 512KB)
                    units = int(match.group(1).replace(',', ''))
                    data['Data_Units_Read_TB'] = round(units * 512 / (1024**3), 2)

            # Data Units Written
            elif 'Data Units Written:' in line:
                match = re.search(r'Data Units Written:\s*([\d,]+)', line)
                if match:
                    # Convert to TB (each unit is typically 512KB)
                    units = int(match.group(1).replace(',', ''))
                    data['Data_Units_Written_TB'] = round(units * 512 / (1024**3), 2)

            # Host Read Commands
            elif 'Host Read Commands:' in line:
                match = re.search(r'Host Read Commands:\s*([\d,]+)', line)
                if match:
                    data['Host_Read_Commands'] = int(match.group(1).replace(',', ''))

            # Host Write Commands
            elif 'Host Write Commands:' in line:
                match = re.search(r'Host Write Commands:\s*([\d,]+)', line)
                if match:
                    data['Host_Write_Commands'] = int(match.group(1).replace(',', ''))

            # Controller Busy Time
            elif 'Controller Busy Time:' in line:
                match = re.search(r'Controller Busy Time:\s*([\d,]+)', line)
                if match:
                    data['Controller_Busy_Time_Minutes'] = int(match.group(1).replace(',', ''))

            # Power Cycles
            elif 'Power Cycles:' in line:
                match = re.search(r'Power Cycles:\s*([\d,]+)', line)
                if match:
                    data['Power_Cycles'] = int(match.group(1).replace(',', ''))

            # Power On Hours
            elif 'Power On Hours:' in line:
                match = re.search(r'Power On Hours:\s*([\d,]+)', line)
                if match:
                    data['Power_On_Hours'] = int(match.group(1).replace(',', ''))

            # Unsafe Shutdowns
            elif 'Unsafe Shutdowns:' in line:
                match = re.search(r'Unsafe Shutdowns:\s*([\d,]+)', line)
                if match:
                    data['Unsafe_Shutdowns'] = int(match.group(1).replace(',', ''))

            # Media and Data Integrity Errors
            elif 'Media and Data Integrity Errors:' in line:
                match = re.search(r'Media and Data Integrity Errors:\s*([\d,]+)', line)
                if match:
                    data['Media_Data_Integrity_Errors'] = int(match.group(1).replace(',', ''))

            # Error Information Log Entries
            elif 'Error Information Log Entries:' in line:
                match = re.search(r'Error Information Log Entries:\s*([\d,]+)', line)
                if match:
                    data['Error_Information_Log_Entries'] = int(match.group(1).replace(',', ''))

            # Warning Comp. Temperature Time
            elif 'Warning Comp. Temperature Time:' in line:
                match = re.search(r'Warning Comp\. Temperature Time:\s*([\d,]+)', line)
                if match:
                    data['Warning_Comp_Temperature_Time_Minutes'] = int(match.group(1).replace(',', ''))

            # Critical Comp. Temperature Time
            elif 'Critical Comp. Temperature Time:' in line:
                match = re.search(r'Critical Comp\. Temperature Time:\s*([\d,]+)', line)
                if match:
                    data['Critical_Comp_Temperature_Time_Minutes'] = int(match.group(1).replace(',', ''))

        return data

    def _parse_sata_smart_data(self, smart_output: str) -> Dict[str, Union[int, float]]:
        """Parse SATA SMART data from smartctl output (best effort mapping)."""
        data = {
            'Critical_Warning': 0,
            'Temperature_Celsius': 0,
            'Available_Spare_Percent': 100,  # Default for SATA
            'Available_Spare_Threshold_Percent': 10,  # Default for SATA
            'Percentage_Used': 0,
            'Data_Units_Read_TB': 0.0,
            'Data_Units_Written_TB': 0.0,
            'Host_Read_Commands': 0,
            'Host_Write_Commands': 0,
            'Controller_Busy_Time_Minutes': 0,
            'Power_Cycles': 0,
            'Power_On_Hours': 0,
            'Unsafe_Shutdowns': 0,
            'Media_Data_Integrity_Errors': 0,
            'Error_Information_Log_Entries': 0,
            'Warning_Comp_Temperature_Time_Minutes': 0,
            'Critical_Comp_Temperature_Time_Minutes': 0
        }

        lines = smart_output.split('\n')

        # Parse SMART attributes table
        in_attributes = False
        for line in lines:
            line = line.strip()

            if 'ID# ATTRIBUTE_NAME' in line:
                in_attributes = True
                continue

            if in_attributes and line and not line.startswith('='):
                parts = line.split()
                if len(parts) >= 10:
                    try:
                        attr_id = int(parts[0])
                        attr_name = parts[1]
                        raw_value = parts[9]

                        # Map common SATA attributes to our parameters
                        if attr_id == 9:  # Power_On_Hours
                            data['Power_On_Hours'] = int(raw_value)
                        elif attr_id == 12:  # Power_Cycle_Count
                            data['Power_Cycles'] = int(raw_value)
                        elif attr_id == 194:  # Temperature_Celsius
                            data['Temperature_Celsius'] = int(raw_value)
                        elif attr_id == 241:  # Total_LBAs_Written
                            # Convert LBAs to TB (assuming 512 bytes per LBA)
                            lbas = int(raw_value)
                            data['Data_Units_Written_TB'] = round(lbas * 512 / (1024**4), 2)
                        elif attr_id == 242:  # Total_LBAs_Read
                            # Convert LBAs to TB (assuming 512 bytes per LBA)
                            lbas = int(raw_value)
                            data['Data_Units_Read_TB'] = round(lbas * 512 / (1024**4), 2)
                        elif attr_id == 199:  # UDMA_CRC_Error_Count
                            data['Media_Data_Integrity_Errors'] = int(raw_value)

                    except (ValueError, IndexError):
                        continue

        return data

    def get_disk_smart_data(self, device: str) -> Optional[Dict[str, Union[str, int, float]]]:
        """Get SMART data for a specific disk device."""
        # Get device information
        info_output = self._run_smartctl(device, ['-i'])
        if not info_output:
            return None

        # Get SMART data
        smart_output = self._run_smartctl(device, ['-A', '-l', 'error'])
        if not smart_output:
            return None

        # Determine disk type
        is_nvme = 'NVMe' in info_output or 'nvme' in device.lower()

        # Parse SMART data based on disk type
        if is_nvme:
            smart_data = self._parse_nvme_smart_data(smart_output)
        else:
            smart_data = self._parse_sata_smart_data(smart_output)

        # Add metadata
        result = {
            'device': device,
            'timestamp': datetime.now().isoformat(),
            'disk_type': 'NVMe' if is_nvme else 'SATA',
            **smart_data
        }

        return result

    def monitor_all_disks(self) -> List[Dict[str, Union[str, int, float]]]:
        """Monitor all available disks and return their SMART data."""
        disks = self.get_disk_list()
        results = []

        for device in disks:
            print(f"Monitoring {device}...", file=sys.stderr)
            smart_data = self.get_disk_smart_data(device)
            if smart_data:
                results.append(smart_data)
            else:
                print(f"Failed to get SMART data for {device}", file=sys.stderr)

        return results

    def save_to_file(self, data: List[Dict], filename: str):
        """Save SMART data to JSON file."""
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Data saved to {filename}", file=sys.stderr)


def main():
    """Main function to run the SMART disk monitor."""
    import argparse

    parser = argparse.ArgumentParser(description='Monitor disk health using SMART data')
    parser.add_argument('--device', '-d', help='Specific device to monitor (e.g., /dev/nvme0n1)')
    parser.add_argument('--output', '-o', help='Output file to save JSON data')
    parser.add_argument('--list', '-l', action='store_true', help='List available devices')
    parser.add_argument('--pretty', '-p', action='store_true', help='Pretty print JSON output')

    args = parser.parse_args()

    try:
        monitor = SmartDiskMonitor()

        if args.list:
            devices = monitor.get_disk_list()
            print("Available devices:", file=sys.stderr)
            for device in devices:
                print(f"  {device}", file=sys.stderr)
            return

        if args.device:
            # Monitor specific device
            smart_data = monitor.get_disk_smart_data(args.device)
            if smart_data:
                results = [smart_data]
            else:
                print(f"Failed to get SMART data for {args.device}", file=sys.stderr)
                return
        else:
            # Monitor all devices
            results = monitor.monitor_all_disks()

        if not results:
            print("No SMART data collected", file=sys.stderr)
            return

        # Output results
        if args.output:
            monitor.save_to_file(results, args.output)

        # Print to stdout
        if args.pretty:
            print(json.dumps(results, indent=2))
        else:
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect(('localhost', 8080))
            sock.sendall(json.dumps(results).encode())
            sock.close()
            print(json.dumps(results))

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        print("Please install smartmontools: sudo apt-get install smartmontools", file=sys.stderr)
        sys.exit(1)
    except PermissionError:
        print("Error: Permission denied. Please run as root or with sudo.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
