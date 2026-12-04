"use strict";

const SESSION_KEY = "papernest_thread_id";

function getOrCreateThreadId(forceNew = false) {
  if (!forceNew) {
    const existing = sessionStorage.getItem(SESSION_KEY);
    if (existing) return existing;
  }
  const fresh =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : "sess-" + Date.now() + "-" + Math.random().toString(16).slice(2);
  sessionStorage.setItem(SESSION_KEY, fresh);
  return fresh;
}

let threadId = getOrCreateThreadId(false);
let isSending = false;

const healthDot = document.getElementById("health-dot");
const healthText = document.getElementById("health-text");
const sessionLabel = document.getElementById("session-id-label");
const productsGrid = document.getElementById("products-grid");
const ordersList = document.getElementById("orders-list");
const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const chatError = document.getElementById("chat-error");

function updateSessionLabel() {
  sessionLabel.textContent = threadId;
}

function appendMessage(role, text, extraClass = "") {
  const bubble = document.createElement("div");
  bubble.className = `msg msg-${role}` + (extraClass ? ` ${extraClass}` : "");
  // Always use textContent so untrusted text is never parsed as HTML
  bubble.textContent = text;
  chatMessages.appendChild(bubble);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return bubble;
}

function showInitialGreeting() {
  chatMessages.textContent = "";
  appendMessage(
    "assistant",
    "Hello! Welcome to PaperNest Stationery Shop. Ask me about our demo products, prices, stock, shop hours, delivery, or tell me what you'd like to order."
  );
}

function showError(message) {
  chatError.textContent = message;
  chatError.hidden = false;
}

function clearError() {
  chatError.textContent = "";
  chatError.hidden = true;
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("Server returned " + res.status);
    const data = await res.json();
    if (data.status === "ok" && data.agent_ready) {
      healthDot.className = "health-dot ok";
      healthText.textContent = "Agent Ready";
    } else {
      healthDot.className = "health-dot err";
      healthText.textContent = "Agent Not Ready";
    }
  } catch {
    healthDot.className = "health-dot err";
    healthText.textContent = "Offline";
  }
}

async function loadProducts() {
  productsGrid.textContent = "";
  const loading = document.createElement("p");
  loading.className = "muted";
  loading.textContent = "Loading products...";
  productsGrid.appendChild(loading);

  try {
    const res = await fetch("/api/products");
    if (!res.ok) throw new Error("Could not load products.");
    const items = await res.json();
    productsGrid.textContent = "";

    if (!items.length) {
      const empty = document.createElement("p");
      empty.className = "muted";
      empty.textContent = "No active products available.";
      productsGrid.appendChild(empty);
      return;
    }

    for (const item of items) {
      const card = document.createElement("article");
      card.className = "card product-card";

      const top = document.createElement("div");
      top.className = "product-top";

      const cat = document.createElement("span");
      cat.className = "product-category";
      cat.textContent = item.category;
      top.appendChild(cat);

      if (item.is_demo) {
        const demo = document.createElement("span");
        demo.className = "demo-tag";
        demo.textContent = "DEMO";
        top.appendChild(demo);
      }

      const title = document.createElement("h3");
      title.textContent = item.name;

      const desc = document.createElement("p");
      desc.className = "product-desc";
      desc.textContent = item.description;

      const meta = document.createElement("div");
      meta.className = "product-meta";

      const price = document.createElement("strong");
      price.textContent = `Rs. ${Number(item.price).toFixed(2)}`;

      const stock = document.createElement("span");
      if (item.stock_quantity > 0) {
        stock.className = "stock-ok";
        stock.textContent = `In stock: ${item.stock_quantity}`;
      } else {
        stock.className = "stock-out";
        stock.textContent = "Out of stock";
      }

      meta.appendChild(price);
      meta.appendChild(stock);

      const askBtn = document.createElement("button");
      askBtn.type = "button";
      askBtn.className = "btn btn-secondary btn-sm";
      askBtn.textContent = "Ask AI about this";
      askBtn.addEventListener("click", () => {
        document.getElementById("chat").scrollIntoView({ behavior: "smooth" });
        chatInput.value = `What is the price and stock of ${item.name}?`;
        chatInput.focus();
      });

      card.appendChild(top);
      card.appendChild(title);
      card.appendChild(desc);
      card.appendChild(meta);
      card.appendChild(askBtn);
      productsGrid.appendChild(card);
    }
  } catch {
    productsGrid.textContent = "";
    const err = document.createElement("p");
    err.className = "muted";
    err.textContent = "Unable to load products from the backend right now.";
    productsGrid.appendChild(err);
  }
}

async function loadSessionOrders() {
  ordersList.textContent = "";
  try {
    const res = await fetch(`/api/orders?thread_id=${encodeURIComponent(threadId)}`);
    if (!res.ok) throw new Error("Failed to load orders.");
    const orders = await res.json();

    if (!orders.length) {
      const empty = document.createElement("p");
      empty.className = "muted";
      empty.textContent = "No confirmed orders in this session yet.";
      ordersList.appendChild(empty);
      return;
    }

    for (const order of orders) {
      const row = document.createElement("div");
      row.className = "order-row";

      const left = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = `Order #${order.id} — ${order.product_name} × ${order.quantity}`;
      const sub = document.createElement("p");
      sub.className = "muted";
      sub.textContent = `Customer: ${order.customer_name} (${order.customer_contact}) • ${order.created_at}`;
      left.appendChild(title);
      left.appendChild(sub);

      const right = document.createElement("strong");
      right.textContent = `Rs. ${Number(order.total_price).toFixed(2)} (${order.status})`;

      row.appendChild(left);
      row.appendChild(right);
      ordersList.appendChild(row);
    }
  } catch {
    const err = document.createElement("p");
    err.className = "muted";
    err.textContent = "Unable to load session orders right now.";
    ordersList.appendChild(err);
  }
}

async function sendMessage(rawText) {
  const text = rawText.trim();
  if (!text || isSending) return;

  clearError();
  isSending = true;
  sendBtn.disabled = true;
  chatInput.disabled = true;

  appendMessage("user", text);
  chatInput.value = "";
  const thinkingBubble = appendMessage("assistant", "Thinking...", "msg-thinking");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, thread_id: threadId }),
    });

    const data = await res.json().catch(() => null);
    if (!res.ok) {
      const detail = (data && data.detail) || "The server could not process your message.";
      throw new Error(detail);
    }

    thinkingBubble.classList.remove("msg-thinking");
    thinkingBubble.textContent = data.answer;
    chatMessages.scrollTop = chatMessages.scrollHeight;

    // If an order was confirmed, refresh session orders & product stock
    if (data.order && data.order.id) {
      await Promise.all([loadSessionOrders(), loadProducts()]);
    }
  } catch (err) {
    thinkingBubble.remove();
    showError(err.message || "Connection error. Please check that the FastAPI server is running.");
  } finally {
    isSending = false;
    sendBtn.disabled = false;
    chatInput.disabled = false;
    chatInput.focus();
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(chatInput.value);
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const prompt = chip.getAttribute("data-prompt");
    if (prompt) sendMessage(prompt);
  });
});

document.getElementById("refresh-products-btn").addEventListener("click", loadProducts);
document.getElementById("refresh-orders-btn").addEventListener("click", loadSessionOrders);
document.getElementById("new-session-btn").addEventListener("click", () => {
  threadId = getOrCreateThreadId(true);
  updateSessionLabel();
  clearError();
  showInitialGreeting();
  loadSessionOrders();
});

// Initialize page
updateSessionLabel();
showInitialGreeting();
checkHealth();
loadProducts();
loadSessionOrders();
