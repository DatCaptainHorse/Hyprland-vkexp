#!/usr/bin/env bash
export HYPRLAND_RENDER_STATS="${HYPRLAND_RENDER_STATS:-/tmp/hypr_vk14_stats.csv}"
exec /mnt/INSTANCES/DEV/Hyprland/build/Hyprland "$@"
