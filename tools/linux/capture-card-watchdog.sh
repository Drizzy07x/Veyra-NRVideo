#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Resets the USB controller of a capture card whose firmware stopped answering.
#
# Some USB3 capture cards (seen with UltraSemi 345f:2131) hang: the kernel logs UVC
# control timeouts (-110) or descriptor read timeouts, and opening the device then
# fails with an I/O error until the card is unplugged. Rebinding its xHCI controller
# revives it without unplugging (other devices on that controller drop for a moment).
# Veyra retries a silent capture every 6 s, so the picture returns by itself.
#
# Run as root (see capture-card-watchdog.service). CARD=vendor:product selects the card.
set -u
CARD="${CARD:-345f:2131}"
MIN_GAP="${MIN_GAP:-60}"          # seconds between resets
VENDOR="${CARD%%:*}" PRODUCT="${CARD##*:}"
STATE=/run/capture-card-watchdog
mkdir -p "$STATE"

# The PCI address of the xHCI controller the card hangs off (remembered: a hung card
# may not be enumerated any more).
find_controller() {
    for d in /sys/bus/usb/devices/*; do
        [ -f "$d/idVendor" ] || continue
        [ "$(cat "$d/idVendor")" = "$VENDOR" ] && [ "$(cat "$d/idProduct")" = "$PRODUCT" ] || continue
        local p
        p=$(readlink -f "$d")
        while [ "$p" != / ]; do
            if [ -e "$p/driver" ] && [ -f "$p/class" ] && [ "$(cat "$p/class")" = 0x0c0330 ]; then
                basename "$p" > "$STATE/controller"
                basename "$(readlink -f "$p/driver")" > "$STATE/driver"
                basename "$d" > "$STATE/port"
                return 0
            fi
            p=$(dirname "$p")
        done
    done
    return 1
}

reset_controller() {
    local now last controller driver
    now=$(date +%s)
    last=$(cat "$STATE/last" 2>/dev/null || echo 0)
    [ $((now - last)) -ge "$MIN_GAP" ] || return
    find_controller
    controller=$(cat "$STATE/controller" 2>/dev/null) || return
    driver=$(cat "$STATE/driver" 2>/dev/null) || return
    echo "$now" > "$STATE/last"
    logger -t capture-card-watchdog "capture card $CARD not answering ($1); resetting controller $controller ($driver)"
    echo "$controller" > "/sys/bus/pci/drivers/$driver/unbind"
    sleep 3
    # Every device on the controller stays dead until it is bound again: retry, and say so if
    # it never comes back.
    local attempt
    for attempt in 1 2 3 4 5; do
        echo "$controller" > "/sys/bus/pci/drivers/$driver/bind" 2>/dev/null
        [ -e "/sys/bus/pci/drivers/$driver/$controller" ] && return
        sleep 2
    done
    logger -t capture-card-watchdog "controller $controller did not bind again to $driver; rebind it by hand or reboot"
}

find_controller || logger -t capture-card-watchdog "capture card $CARD not present yet"
journalctl -k -f -n 0 -o cat | while read -r line; do
    port=$(cat "$STATE/port" 2>/dev/null || echo none)
    case "$line" in
        *"uvcvideo $port:"*"-110"*|*"usb $port: device descriptor read"*"error -110"*|*"usb $port: Device not responding"*)
            reset_controller "$line" ;;
        *"New USB device found, idVendor=$VENDOR, idProduct=$PRODUCT"*)
            sleep 1; find_controller ;;
    esac
done
