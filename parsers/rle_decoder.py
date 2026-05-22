"""
RDP Interleaved Run-Length Encoding (RLE) decoder.

Used to decompress bitmap tile data in .bmc cache files.
Based on MS-RDPBCGR specification for Interleaved RLE Bitmap Compression.

The RLE stream encodes pixel runs using command bytes. The high nibble
of each command byte identifies the operation; the low nibble (and
sometimes the next byte) encodes the run length.
"""


class RleDecodeError(ValueError):
    """Raised when the RLE stream is malformed or truncated.

    Callers should treat this as a non-recoverable parse error for the
    affected tile.  The message includes the stream offset for diagnostics.
    """


def _check_src(data: bytes, src: int, need: int, label: str) -> None:
    """Raise RleDecodeError if there are fewer than *need* bytes left at *src*."""
    if src + need > len(data):
        raise RleDecodeError(
            f"Truncated RLE stream at src={src}: need {need} more bytes for {label} "
            f"(stream length={len(data)})"
        )


def _read_length(data: bytes, offset: int, header: int) -> tuple[int, int]:
    """Extract run length from command header and optional extra bytes.

    Returns (length, new_offset).
    Raises RleDecodeError on truncation.
    """
    length = header & 0x0F
    if length == 0:
        _check_src(data, offset, 1, "MEGA run length byte")
        length = data[offset] + 16
        offset += 1
        if length == 16 + 255:
            _check_src(data, offset, 2, "MEGA_MEGA run length word")
            length = data[offset] | (data[offset + 1] << 8)
            offset += 2
    return length, offset


def decode_rle(data: bytes, width: int, height: int, bpp: int,
               allow_partial: bool = False) -> bytes:
    """Decode RDP Interleaved RLE compressed bitmap data.

    Args:
        data: Compressed RLE data bytes.
        width: Tile width in pixels.
        height: Tile height in pixels.
        bpp: Bytes per pixel (1, 2, 3, or 4).

    Returns:
        Decompressed raw pixel data (bottom-up row order, same as input format).
    """
    out = bytearray(width * height * bpp)
    src = 0
    dst = 0
    total = width * height * bpp
    row_size = width * bpp

    fg_pixel = b"\xFF" * bpp  # Default foreground is white
    bg_pixel = b"\x00" * bpp  # Background is black

    insert_fg = False  # For "fill or mix" runs, first pixel uses fg

    while src < len(data) and dst < total:
        cmd = data[src]
        src += 1
        opcode = cmd >> 4  # High nibble

        try:
            if opcode == 0x0:
                # REGULAR_BG_RUN
                length, src = _read_length(data, src, cmd)
                for _ in range(length):
                    if dst < total:
                        for b in range(bpp):
                            prev = out[dst - row_size] if dst >= row_size else 0
                            out[dst] = prev ^ bg_pixel[b]
                            dst += 1

            elif opcode == 0x1:
                # REGULAR_FG_RUN
                length, src = _read_length(data, src, cmd)
                for _ in range(length):
                    if dst < total:
                        for b in range(bpp):
                            prev = out[dst - row_size] if dst >= row_size else 0
                            out[dst] = prev ^ fg_pixel[b]
                            dst += 1

            elif opcode in (0x2, 0x3):
                # REGULAR_FGBG_IMAGE (0x2) or REGULAR_FGBG_IMAGE variant (0x3)
                if opcode == 0x2:
                    length, src = _read_length(data, src, cmd)
                    length *= 8
                else:
                    length = (cmd & 0x0F) * 8 if (cmd & 0x0F) != 0 else 8

                mask_bytes = (length + 7) // 8
                for mi in range(mask_bytes):
                    if src >= len(data):
                        break
                    mask = data[src]
                    src += 1
                    for bit in range(8):
                        if mi * 8 + bit >= length:
                            break
                        if dst >= total:
                            break
                        if mask & (1 << bit):
                            for b in range(bpp):
                                prev = out[dst - row_size] if dst >= row_size else 0
                                out[dst] = prev ^ fg_pixel[b]
                                dst += 1
                        else:
                            for b in range(bpp):
                                prev = out[dst - row_size] if dst >= row_size else 0
                                out[dst] = prev ^ bg_pixel[b]
                                dst += 1

            elif opcode == 0x4:
                # REGULAR_COLOR_RUN
                length, src = _read_length(data, src, cmd)
                _check_src(data, src, bpp, "COLOR_RUN colour")
                color = data[src : src + bpp]
                if len(color) < bpp:
                    raise RleDecodeError(f"Short colour read at src={src}: got {len(color)}, need {bpp}")
                src += bpp
                for _ in range(length):
                    if dst < total:
                        out[dst : dst + bpp] = color
                        dst += bpp

            elif opcode == 0x5:
                # REGULAR_FGBG_IMAGE with explicit fg color change
                length, src = _read_length(data, src, cmd)
                fg_pixel = data[src : src + bpp]
                src += bpp
                length *= 8
                mask_bytes = (length + 7) // 8
                for mi in range(mask_bytes):
                    if src >= len(data):
                        break
                    mask = data[src]
                    src += 1
                    for bit in range(8):
                        if mi * 8 + bit >= length:
                            break
                        if dst >= total:
                            break
                        if mask & (1 << bit):
                            for b in range(bpp):
                                prev = out[dst - row_size] if dst >= row_size else 0
                                out[dst] = prev ^ fg_pixel[b]
                                dst += 1
                        else:
                            for b in range(bpp):
                                prev = out[dst - row_size] if dst >= row_size else 0
                                out[dst] = prev ^ bg_pixel[b]
                                dst += 1

            elif opcode == 0x8:
                # LITE_SET_FG_FG_RUN - set new fg color then fg run
                _check_src(data, src, bpp, "LITE_SET_FG colour")
                fg_pixel = data[src : src + bpp]
                src += bpp
                length, src = _read_length(data, src, cmd)
                for _ in range(length):
                    if dst < total:
                        for b in range(bpp):
                            prev = out[dst - row_size] if dst >= row_size else 0
                            out[dst] = prev ^ fg_pixel[b]
                            dst += 1

            elif opcode == 0x9:
                # LITE_DITHERED_RUN
                length, src = _read_length(data, src, cmd)
                _check_src(data, src, bpp * 2, "DITHERED_RUN colours")
                color1 = data[src : src + bpp]
                src += bpp
                color2 = data[src : src + bpp]
                src += bpp
                for i in range(length):
                    if dst < total:
                        c = color1 if i % 2 == 0 else color2
                        out[dst : dst + bpp] = c
                        dst += bpp

            elif opcode == 0xC:
                # MEGA_MEGA_BG_RUN
                _check_src(data, src, 2, "MEGA_MEGA_BG_RUN length")
                length = data[src] | (data[src + 1] << 8)
                src += 2
                for _ in range(length):
                    if dst < total:
                        for b in range(bpp):
                            prev = out[dst - row_size] if dst >= row_size else 0
                            out[dst] = prev ^ bg_pixel[b]
                            dst += 1

            elif opcode == 0xD:
                # MEGA_MEGA_FG_RUN
                _check_src(data, src, 2, "MEGA_MEGA_FG_RUN length")
                length = data[src] | (data[src + 1] << 8)
                src += 2
                for _ in range(length):
                    if dst < total:
                        for b in range(bpp):
                            prev = out[dst - row_size] if dst >= row_size else 0
                            out[dst] = prev ^ fg_pixel[b]
                            dst += 1

            elif opcode == 0xE:
                # MEGA_MEGA_COLOR_IMAGE (literal copy)
                _check_src(data, src, 2, "MEGA_MEGA_COLOR_IMAGE length")
                length = data[src] | (data[src + 1] << 8)
                src += 2
                nbytes = length * bpp
                _check_src(data, src, nbytes, "MEGA_MEGA_COLOR_IMAGE pixel data")
                if dst + nbytes > total:
                    raise RleDecodeError(
                        f"MEGA_MEGA_COLOR_IMAGE would write {nbytes} bytes past dst={dst}, "
                        f"total={total}"
                    )
                out[dst : dst + nbytes] = data[src : src + nbytes]
                dst += nbytes
                src += nbytes

            elif opcode == 0xF:
                # SPECIAL codes
                special = cmd & 0x0F

                if special == 0x0:
                    # SPECIAL_BG_RUN (single pixel bg)
                    if dst < total:
                        for b in range(bpp):
                            prev = out[dst - row_size] if dst >= row_size else 0
                            out[dst] = prev ^ bg_pixel[b]
                            dst += 1

                elif special == 0x1:
                    # SPECIAL_FG_RUN (single pixel fg)
                    if dst < total:
                        for b in range(bpp):
                            prev = out[dst - row_size] if dst >= row_size else 0
                            out[dst] = prev ^ fg_pixel[b]
                            dst += 1

                elif special == 0xD:
                    # WHITE fill (single pixel)
                    if dst < total:
                        out[dst : dst + bpp] = b"\xFF" * bpp
                        dst += bpp

                elif special == 0xE:
                    # BLACK fill (single pixel)
                    if dst < total:
                        out[dst : dst + bpp] = b"\x00" * bpp
                        dst += bpp

                else:
                    # Unknown special code, skip
                    pass

            else:
                # Unknown opcode — raise rather than silently skip
                raise RleDecodeError(
                    f"Unknown RLE opcode 0x{opcode:X} (cmd=0x{cmd:02X}) "
                    f"at src={src - 1}, dst={dst}"
                )

        except RleDecodeError:
            raise  # propagate to caller — let bmc_parser record the error
        except (IndexError, ValueError) as exc:
            raise RleDecodeError(
                f"Malformed RLE stream at src={src}, dst={dst}: {exc}"
            ) from exc

    if dst < total and not allow_partial:
        raise RleDecodeError(
            f"RLE decode incomplete: wrote {dst}/{total} pixels"
        )

    return bytes(out[:total])
