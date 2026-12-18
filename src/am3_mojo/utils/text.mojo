from std.math import copysign
from std.utils.numerics import isfinite


def format_number(x: Float64, exact: Bool = False) -> String:
    """The numbers are for people to read: 1e3, 3.3e4, 2.5e-5 and 0.01, where
    String(Float64) writes 1000.0, 33000.0 and 2.5e-05. They have six
    significant digits, as AM3's std::cout printed them. Error messages ask
    for exact, which gives all the digits, because otherwise a value right
    past a bound prints as the bound. With exact, the text also keeps the
    sign of -0.0, which set_mag_field rejects."""
    if not isfinite(x):
        return String(x)
    if x == 0.0:
        return "-0" if exact and copysign(1.0, x) < 0.0 else "0"
    if x < 0.0:
        return "-" + format_number(-x, exact)
    var digits = List[Int]()
    var power = -1
    var exponent = 0
    var exponent_sign = 1
    var in_exponent = False
    var after_dot = False
    var s = String(x)
    var keep = 17 if exact else 6
    for byte in s.as_bytes():
        var c = Int(byte)
        if c == ord("e"):
            in_exponent = True
        elif in_exponent:
            if c == ord("-"):
                exponent_sign = -1
            elif c != ord("+"):
                exponent = 10 * exponent + c - ord("0")
        elif c == ord("."):
            after_dot = True
        elif len(digits) > 0 or c != ord("0"):
            digits.append(c - ord("0"))
            if not after_dot:
                power += 1
        elif after_dot:
            power -= 1
    power += exponent_sign * exponent
    if len(digits) > keep:
        var up = digits[keep] >= 5
        digits.resize(keep, 0)
        if up:
            var i = keep - 1
            while True:
                digits[i] += 1
                if digits[i] < 10:
                    break
                digits[i] = 0
                if i == 0:
                    digits[0] = 1
                    power += 1
                    break
                i -= 1
    while len(digits) > 1 and digits[len(digits) - 1] == 0:
        _ = digits.pop()
    var text = String()
    for d in digits:
        text += String(d)
    var n = len(digits)
    if power >= 3 or power <= -3:
        var mantissa = String(text[byte=:1])
        if n > 1:
            mantissa += "." + String(text[byte=1:])
        return mantissa + "e" + String(power)
    if power < 0:
        return "0." + "0" * (-power - 1) + text
    if n <= power + 1:
        return text + "0" * (power + 1 - n)
    return (
        String(text[byte = : power + 1])
        + "."
        + String(text[byte = power + 1 :])
    )


# ------------------------------------------------------------------------------
# the columns of what init_kernels prints: the switch table
# (print_process_switches), the parameters (RunParams.print_params) and the
# kernels
# ------------------------------------------------------------------------------
# A label has at most LABEL_WIDTH characters, so at least 2 spaces remain
# before VALUE_COLUMN.
comptime LABEL_WIDTH = 28
comptime VALUE_COLUMN = 34
# In the switch table, a note has at most 21 characters.
comptime EMISSION_COLUMN = 41
comptime COOLING_COLUMN = 51
comptime NOTE_COLUMN = 59
comptime PROTONS_COLUMN = 48
# In the kernel table, the status (built or kept) is in the value column, and
# the detail follows it.
comptime DETAIL_COLUMN = 40
comptime LINE_WIDTH = 80


def cells(head: String, values: List[String], columns: List[Int]) -> String:
    var line = head
    for k in range(len(values)):
        if values[k].byte_length() == 0:
            continue
        var n = line.byte_length()
        line += " " * (columns[k] - n if n < columns[k] else 1)
        line += values[k]
    debug_assert(
        line.byte_length() <= LINE_WIDTH,
        "a printed line wider than 80 columns: ",
        line,
    )
    return line^


def row(
    label: String, values: List[String], columns: List[Int], indent: Int = 4
) -> String:
    debug_assert(
        label.byte_length() <= LABEL_WIDTH,
        "a row label longer than 28 characters: ",
        label,
    )
    return cells(" " * indent + label, values, columns)


def wrap(
    items: List[String], width: Int = LINE_WIDTH - VALUE_COLUMN
) -> List[String]:
    var lines = List[String]()
    var line = String()
    for item in items:
        if line.byte_length() == 0:
            line = item
        elif line.byte_length() + 1 + item.byte_length() > width:
            lines.append(line)
            line = item
        else:
            line += " " + item
    lines.append(line)
    return lines^


def print_row(label: String, items: List[String] = [], indent: Int = 4):
    var lines = wrap(items)
    print(row(label, [lines[0]], [VALUE_COLUMN], indent))
    for i in range(1, len(lines)):
        print(cells("", [lines[i]], [VALUE_COLUMN]))
