import asyncio
from bleak import BleakClient

ADDRESS = "F0:48:9C:98:12:24"
CHAR_UUID = "abcdef01-1234-5678-1234-56789abcdef0"

async def main():
    print("Connecting...")
    async with BleakClient(ADDRESS, timeout=30.0) as client:
        print("Connected:", client.is_connected)

        for val in [0, 40, 80, 120, 180, 200, 0]:
            print("Sending", val)
            await client.write_gatt_char(CHAR_UUID, bytes([val]), response=False)
            await asyncio.sleep(2)

asyncio.run(main())