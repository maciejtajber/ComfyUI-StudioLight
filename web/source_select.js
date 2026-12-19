/**
 * ComfyUI-StudioLight — Master Mode Switch + Live Path Muter
 *
 * Draws a crisp two-position studio console toggle on StudioLightModeSwitch:
 *   [ RELIGHT PHOTO ]  |  [ ✨ CREATE FROM PROMPT ]
 *
 * Clicking either button:
 *   1. Updates the serialized `mode` widget (no widget-array mutation).
 *   2. Walks the graph from StudioLightSourceSelect and live-mutes (mode = 2)
 *      the unused branch (Create sector in RELIGHT PHOTO mode; LoadImage in
 *      CREATE FROM PROMPT mode) while preserving manual Ctrl+B bypass (mode = 4).
 */

import { app } from "../../scripts/app.js";

const MODE_RELIGHT = "💡 RELIGHT IMAGE";
const MODE_CREATE = "✨ CREATE FROM PROMPT";

const SHARED_STOP_TYPES = new Set([
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "LoraLoaderModelOnly",
    "CheckpointLoaderSimple",
    "StudioLightSceneContract",
    "StudioLightModeSwitch",
    "PrimitiveStringMultiline",
    "PromptBlock",
]);

function normalizeMode(val) {
    if (val === MODE_CREATE || val === "CREATE FROM PROMPT" || val === "Create Base Plate") {
        return MODE_CREATE;
    }
    return MODE_RELIGHT;
}

function drawRoundedRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + w - radius, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
    ctx.lineTo(x + w, y + h - radius);
    ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
    ctx.lineTo(x + radius, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
}

function getLink(graph, linkId) {
    if (linkId == null || !graph?.links) return null;
    if (graph.links instanceof Map) return graph.links.get(linkId) || null;
    return graph.links[linkId] || null;
}

function findRouterForSwitch(graph, switchNode) {
    if (!graph?._nodes) return null;
    const outLinks = switchNode.outputs?.[0]?.links || [];
    for (const lid of outLinks) {
        const link = getLink(graph, lid);
        if (!link) continue;
        const target = graph.getNodeById?.(link.target_id);
        if (target?.type === "StudioLightSourceSelect") return target;
    }
    return graph._nodes.find((n) => n.type === "StudioLightSourceSelect") || null;
}

function collectExclusiveUpstream(graph, routerNode, inputName) {
    const inp = routerNode?.inputs?.find((i) => i.name === inputName);
    if (!inp || inp.link == null) return [];
    const entryLink = getLink(graph, inp.link);
    if (!entryLink) return [];

    const entryNode = graph.getNodeById?.(entryLink.origin_id);
    if (!entryNode) return [];

    if (inputName === "loaded_image") {
        return [entryNode];
    }

    // Walk backward from created_plate and keep ONLY nodes whose outputs
    // exclusively feed the Create branch (never muting shared loaders/prompts/negatives).
    const visited = new Set();
    const candidates = [];
    const queue = [entryNode];

    while (queue.length) {
        const curr = queue.shift();
        if (!curr || visited.has(curr.id)) continue;
        if (SHARED_STOP_TYPES.has(curr.type)) continue;
        visited.add(curr.id);
        candidates.push(curr);

        for (const inSlot of curr.inputs || []) {
            if (inSlot.link == null) continue;
            const link = getLink(graph, inSlot.link);
            if (!link) continue;
            const src = graph.getNodeById?.(link.origin_id);
            if (src && !visited.has(src.id) && !SHARED_STOP_TYPES.has(src.type)) {
                queue.push(src);
            }
        }
    }

    // Prune any candidate that feeds a node outside {candidates U routerNode}
    const allowedTargets = new Set(candidates.map((n) => n.id));
    allowedTargets.add(routerNode.id);

    let changed = true;
    while (changed) {
        changed = false;
        for (const n of [...candidates]) {
            if (!allowedTargets.has(n.id)) continue;
            let feedsOutside = false;
            for (const outSlot of n.outputs || []) {
                for (const lid of outSlot.links || []) {
                    const link = getLink(graph, lid);
                    if (link && !allowedTargets.has(link.target_id)) {
                        feedsOutside = true;
                        break;
                    }
                }
                if (feedsOutside) break;
            }
            if (feedsOutside) {
                allowedTargets.delete(n.id);
                changed = true;
            }
        }
    }

    return candidates.filter((n) => allowedTargets.has(n.id));
}

function setBranchActive(nodes, active) {
    for (const n of nodes) {
        if (active) {
            if (n.mode === 2) {
                n.mode = n._studioWasBypassed ? 4 : 0;
                delete n._studioWasBypassed;
            }
        } else {
            if (n.mode === 4) {
                n._studioWasBypassed = true;
            }
            n.mode = 2; // Muted / Never
        }
    }
}

function applyModeToGraph(switchNode, mode) {
    const graph = switchNode.graph || app.graph;
    if (!graph) return;
    const router = findRouterForSwitch(graph, switchNode);
    if (!router) return;

    const norm = normalizeMode(mode);
    const photoNodes = collectExclusiveUpstream(graph, router, "loaded_image");
    const createNodes = collectExclusiveUpstream(graph, router, "created_plate");

    if (norm === MODE_RELIGHT) {
        setBranchActive(photoNodes, true);
        setBranchActive(createNodes, false);
    } else {
        setBranchActive(photoNodes, false);
        setBranchActive(createNodes, true);
    }

    // Keep router's own widget synced as fallback for standalone inspection
    const routerMode = router.widgets?.find((w) => w.name === "mode");
    if (routerMode) {
        routerMode.value = norm;
    }

    graph.setDirtyCanvas?.(true, true);
}

function getButtonGeometry(node) {
    const w = node.size?.[0] || 800;
    const margin = 16;
    const gap = 12;
    const topY = 26;
    const btnH = 48;
    const innerW = Math.max(w - margin * 2, 240);
    const btnW = (innerW - gap) / 2;
    return {
        margin,
        gap,
        topY,
        btnH,
        innerW,
        btnW,
        leftX: margin,
        rightX: margin + btnW + gap,
    };
}

function attachMasterSwitch(node) {
    if (node._studioMasterSwitchAttached) return;
    node._studioMasterSwitchAttached = true;

    const modeWidget = node.widgets?.find((w) => w.name === "mode");
    if (modeWidget) {
        modeWidget.value = normalizeMode(modeWidget.value);
        modeWidget.computeSize = () => [0, -4];
        modeWidget.draw = () => {};
    }

    if (node.size && node.size[1] < 120) {
        node.size[1] = 125;
    }

    const origDrawFg = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
        if (origDrawFg) origDrawFg.apply(this, arguments);
        if (this.flags?.collapsed) return;

        const wWidget = this.widgets?.find((w) => w.name === "mode");
        const mode = normalizeMode(wWidget?.value);
        const isRelight = mode === MODE_RELIGHT;
        const g = getButtonGeometry(this);

        ctx.save();
        // Reset ALL shadow state so LiteGraph's node drop-shadow never bleeds into text
        ctx.shadowColor = "transparent";
        ctx.shadowBlur = 0;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 0;

        // Recessed console housing
        drawRoundedRect(ctx, g.margin - 5, g.topY - 5, g.innerW + 10, g.btnH + 10, 10);
        ctx.fillStyle = "#0d1015";
        ctx.fill();
        ctx.strokeStyle = "#262d38";
        ctx.lineWidth = 1;
        ctx.stroke();

        const buttons = [
            {
                x: g.leftX,
                active: isRelight,
                label: "💡 RELIGHT IMAGE",
                activeFill: "#123f3c",
                activeStroke: "#2dd4bf",
                activeLed: "#2dd4bf",
                activeText: "#f0fdfa",
            },
            {
                x: g.rightX,
                active: !isRelight,
                label: "✨ CREATE FROM PROMPT",
                activeFill: "#472c0e",
                activeStroke: "#f59e0b",
                activeLed: "#f59e0b",
                activeText: "#fffbeb",
            },
        ];

        for (const btn of buttons) {
            drawRoundedRect(ctx, btn.x, g.topY, g.btnW, g.btnH, 7);
            ctx.fillStyle = btn.active ? btn.activeFill : "#181c23";
            ctx.fill();
            ctx.strokeStyle = btn.active ? btn.activeStroke : "#2a313c";
            ctx.lineWidth = btn.active ? 1.8 : 1;
            ctx.stroke();

            // Crisp LED indicator dot (no persistent shadow leak)
            const ledX = btn.x + 20;
            const ledY = g.topY + g.btnH / 2;
            ctx.save();
            ctx.beginPath();
            ctx.arc(ledX, ledY, 4.8, 0, Math.PI * 2);
            ctx.fillStyle = btn.active ? btn.activeLed : "#3b4250";
            if (btn.active) {
                ctx.shadowColor = btn.activeLed;
                ctx.shadowBlur = 10;
                ctx.shadowOffsetX = 0;
                ctx.shadowOffsetY = 0;
            }
            ctx.fill();
            ctx.restore();

            // Button label (strictly zero shadow)
            ctx.shadowColor = "transparent";
            ctx.shadowBlur = 0;
            ctx.shadowOffsetX = 0;
            ctx.shadowOffsetY = 0;
            ctx.fillStyle = btn.active ? btn.activeText : "#7c8594";
            ctx.font = btn.active
                ? "700 13px Inter, system-ui, -apple-system, sans-serif"
                : "600 13px Inter, system-ui, -apple-system, sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(btn.label, btn.x + g.btnW / 2 + 8, g.topY + g.btnH / 2 + 0.5);
        }

        // Clean status strip below buttons
        const statusY = g.topY + g.btnH + 22;
        ctx.fillStyle = isRelight ? "#5eead4" : "#fbbf24";
        ctx.font = "600 11px Inter, system-ui, -apple-system, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const statusText = isRelight
            ? "ACTIVE: 💡 RELIGHT IMAGE  ·  ✨ CREATE FROM PROMPT AUTO-MUTED (0s)"
            : "ACTIVE: ✨ CREATE FROM PROMPT  ·  💡 YOUR IMAGE AUTO-MUTED";
        ctx.fillText(statusText, g.margin + g.innerW / 2, statusY);

        ctx.restore();
    };

    const origMouseDown = node.onMouseDown;
    node.onMouseDown = function (e, pos, graphcanvas) {
        if (!this.flags?.collapsed && pos) {
            const g = getButtonGeometry(this);
            const inY = pos[1] >= g.topY - 6 && pos[1] <= g.topY + g.btnH + 6;
            const inX = pos[0] >= g.margin - 6 && pos[0] <= g.margin + g.innerW + 6;
            if (inY && inX) {
                const nextMode = pos[0] < g.margin + g.innerW / 2 ? MODE_RELIGHT : MODE_CREATE;
                const wWidget = this.widgets?.find((w) => w.name === "mode");
                if (wWidget) {
                    wWidget.value = nextMode;
                    wWidget.callback?.(nextMode, graphcanvas, this, pos, e);
                }
                applyModeToGraph(this, nextMode);
                this.setDirtyCanvas?.(true, true);
                return true;
            }
        }
        return origMouseDown ? origMouseDown.apply(this, arguments) : false;
    };
}

app.registerExtension({
    name: "StudioLight.MasterModeSwitch",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "StudioLightModeSwitch") return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origCreated?.apply(this, arguments);
            attachMasterSwitch(this);
            return res;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const res = origConfigure?.apply(this, arguments);
            attachMasterSwitch(this);
            const wWidget = this.widgets?.find((w) => w.name === "mode");
            const mode = normalizeMode(wWidget?.value);
            setTimeout(() => applyModeToGraph(this, mode), 80);
            return res;
        };
    },
});
