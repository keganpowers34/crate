"""Split a Linux initrd into its concatenated segments; print what each is."""
import sys

data = open(sys.argv[1], 'rb').read()
out = sys.argv[2] if len(sys.argv) > 2 else None
pos, n = 0, 0
while pos < len(data):
    while pos < len(data) and data[pos] == 0:
        pos += 1
    if pos >= len(data):
        break
    if data[pos:pos + 6] in (b'070701', b'070702'):
        start = pos
        files = 0
        while True:
            h = data[pos:pos + 110]
            namesize = int(h[94:102], 16)
            filesize = int(h[54:62], 16)
            name = data[pos + 110:pos + 110 + namesize - 1].decode()
            pos += 110 + namesize
            pos += -pos % 4
            pos += filesize
            pos += -pos % 4
            if name == 'TRAILER!!!':
                break
            files += 1
        print(f'seg{n}: newc at {start}, {pos - start} bytes, {files} entries')
        if out:
            open(f'{out}.{n}.cpio', 'wb').write(data[start:pos])
    else:
        magic = data[pos:pos + 4].hex()
        print(f'seg{n}: compressed at {pos}, magic {magic}, {len(data) - pos} bytes')
        if out:
            open(f'{out}.{n}.z', 'wb').write(data[pos:])
        break
    n += 1
