import webbrowser

import sys
import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from src.classifier import SpamNaiveBayesClassifier
from src.graph import build_decision_figure
from src.imap_scanner import ScannedEmail, scan_inbox_readonly
from src.language import detect_language
from src.preprocessing import preprocess_dataset
from src.search import KeywordBestFirstSearcher

matplotlib.use("TkAgg")
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def resource_path(relative: str) -> Path:
    """Resolve asset paths both in normal Python and inside a PyInstaller .exe."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / relative


class SpamLensApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("SpamLens AI — Explainable Spam Detector & Read-Only Inbox Agent")
        self.geometry("1180x760")
        self.minsize(1020, 680)

        self.clf: SpamNaiveBayesClassifier | None = None
        self.searcher: KeywordBestFirstSearcher | None = None
        self.dataset_path: Path | None = None
        self.current_fig = None
        self.graph_canvas = None
        self.cm_fig = None
        self.cm_canvas = None

        self._build_header()
        self._build_tabs()
        self._auto_load_default_dataset()

    def _build_header(self):
        header = ctk.CTkFrame(self, height=58, corner_radius=0, fg_color="#0F172A")
        header.pack(fill="x")
        ctk.CTkLabel(
            header,
            text="SpamLens AI",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color="#F8FAFC",
        ).pack(side="left", padx=20, pady=12)
        ctk.CTkLabel(
            header,
            text="Naive Bayes + Best-First Keyword Search + Decision Graph + Read-Only Inbox Scanner",
            font=ctk.CTkFont(size=12),
            text_color="#94A3B8",
        ).pack(side="left", padx=6)
        self.model_status_lbl = ctk.CTkLabel(
            header,
            text="Model: Not Trained",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#FBBF24",
        )
        self.model_status_lbl.pack(side="right", padx=20)

    def _build_tabs(self):
        self.tabs = ctk.CTkTabview(self, corner_radius=10)
        self.tabs.pack(fill="both", expand=True, padx=14, pady=10)

        self.tab_analyze = self.tabs.add("1. Live Email Analyzer")
        self.tab_train = self.tabs.add("2. Dataset & Model Trainer")
        self.tab_inbox = self.tabs.add("3. Read-Only Inbox Scanner")

        self._build_analyze_tab()
        self._build_train_tab()
        self._build_inbox_tab()

    # ---------------- TAB 1: LIVE ANALYZER ----------------
    def _build_analyze_tab(self):
        left = ctk.CTkFrame(self.tab_analyze, width=440)
        left.pack(side="left", fill="both", expand=False, padx=(6, 8), pady=6)
        left.pack_propagate(False)

        ctk.CTkLabel(left, text="Email / Message Text (English)", font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", padx=12, pady=(10, 4)
        )
        self.email_box = ctk.CTkTextbox(left, height=160, font=ctk.CTkFont(size=12))
        self.email_box.pack(fill="x", padx=12, pady=4)
        self.email_box.insert(
            "1.0",
            "Congratulations! You won a FREE prize of $1000 cash. Call now to claim your urgent reward!",
        )

        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=6)
        ctk.CTkButton(btn_row, text="Analyze Email", command=self.analyze_email, width=140, fg_color="#2563EB").pack(
            side="left", padx=(0, 6)
        )
        ctk.CTkButton(btn_row, text="Load .txt / .eml", command=self.load_email_file, width=120, fg_color="#334155").pack(
            side="left", padx=(0, 6)
        )
        ctk.CTkButton(btn_row, text="Clear", command=lambda: self.email_box.delete("1.0", "end"), width=70, fg_color="#475569").pack(
            side="left"
        )

        self.result_banner = ctk.CTkLabel(
            left,
            text="Ready — click 'Analyze Email'",
            font=ctk.CTkFont(size=15, weight="bold"),
            corner_radius=8,
            fg_color="#1E293B",
            height=46,
        )
        self.result_banner.pack(fill="x", padx=12, pady=(6, 8))

        ctk.CTkLabel(left, text="Top Keywords (Best-First Search + LLR)", font=ctk.CTkFont(size=13, weight="bold")).pack(
            anchor="w", padx=12, pady=(4, 2)
        )
        self.kw_box = ctk.CTkTextbox(left, font=ctk.CTkFont(family="Consolas", size=12))
        self.kw_box.pack(fill="both", expand=True, padx=12, pady=(4, 10))

        # Right panel: Decision Graph
        right = ctk.CTkFrame(self.tab_analyze)
        right.pack(side="right", fill="both", expand=True, padx=(4, 6), pady=6)

        top_bar = ctk.CTkFrame(right, fg_color="transparent")
        top_bar.pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkLabel(top_bar, text="Decision Path Graph", font=ctk.CTkFont(size=14, weight="bold")).pack(side="left")
        ctk.CTkButton(top_bar, text="Save Graph PNG", command=self.save_current_graph, width=130, fg_color="#0F766E").pack(
            side="right"
        )

        self.graph_holder = ctk.CTkFrame(right, fg_color="#1E293B", corner_radius=8)
        self.graph_holder.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        self.graph_placeholder = ctk.CTkLabel(
            self.graph_holder, text="Decision graph will appear here after analysis.", text_color="#94A3B8"
        )
        self.graph_placeholder.pack(expand=True)

    def load_email_file(self):
        path = filedialog.askopenfilename(filetypes=[("Text / Email", "*.txt *.eml"), ("All files", "*.*")])
        if path:
            content = Path(path).read_text(encoding="utf-8", errors="replace")
            self.email_box.delete("1.0", "end")
            self.email_box.insert("1.0", content)

    def analyze_email(self):
        if not self.searcher:
            messagebox.showwarning("Model Not Ready", "Please load a dataset and train the model in Tab 2 first.")
            return

        text = self.email_box.get("1.0", "end").strip()
        if not text:
            return

        lang = detect_language(text)
        if lang != "english":
            self.result_banner.configure(
                text="UNSUPPORTED LANGUAGE — Persian / Non-English not supported in current model",
                fg_color="#B45309",
                text_color="#FFFFFF",
            )
            self.kw_box.delete("1.0", "end")
            self.kw_box.insert(
                "1.0",
                "Detected non-English (e.g., Persian) text.\n"
                "Current model is trained on the English SMS Spam Collection dataset.\n"
                "Tip: Load a Persian dataset in Tab 2 to train a Persian model.",
            )
            self._clear_graph()
            return

        self._clear_graph()
        fig, res = build_decision_figure(text, self.searcher, top_k=5)
        self.current_fig = fig
        pred = res["prediction"]
        spam_p = pred["probabilities"]["spam"]
        ham_p = pred["probabilities"]["ham"]

        if pred["label"] == "spam":
            self.result_banner.configure(
                text=f"SPAM  |  Confidence: {spam_p:.1%}  (Expanded {res['states_expanded']} states)",
                fg_color="#DC2626",
                text_color="#FFFFFF",
            )
        else:
            self.result_banner.configure(
                text=f"HAM (Safe)  |  Confidence: {ham_p:.1%}  (Expanded {res['states_expanded']} states)",
                fg_color="#0F766E",
                text_color="#FFFFFF",
            )

        self.kw_box.delete("1.0", "end")
        header = f"{'Word':<16} {'LLR':>8} {'LR':>9}   {'Class'}\n" + "-" * 46 + "\n"
        self.kw_box.insert("end", header)
        for kw in res["keywords"]:
            self.kw_box.insert(
                "end", f"{kw.word:<16} {kw.llr:>+8.3f} {kw.likelihood_ratio:>8.2f}x   -> {kw.direction.upper()}\n"
            )

        self.graph_canvas = FigureCanvasTkAgg(fig, master=self.graph_holder)
        self.graph_canvas.draw()
        self.graph_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

    def _clear_graph(self):
        if self.graph_canvas is not None:
            self.graph_canvas.get_tk_widget().destroy()
            self.graph_canvas = None
        if self.current_fig is not None:
            plt.close(self.current_fig)
            self.current_fig = None
        if self.graph_placeholder.winfo_exists():
            self.graph_placeholder.pack_forget()

    def save_current_graph(self):
        if self.current_fig is None:
            messagebox.showinfo("No Graph", "Analyze an English email first to generate a graph.")
            return
        save_to = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG Image", "*.png")])
        if save_to:
            self.current_fig.savefig(save_to, dpi=200, bbox_inches="tight")
            messagebox.showinfo("Saved", f"Decision graph saved to:\n{save_to}")

    # ---------------- TAB 2: DATASET & TRAINER ----------------
    def _build_train_tab(self):
        top = ctk.CTkFrame(self.tab_train)
        top.pack(fill="x", padx=10, pady=8)

        self.dataset_lbl = ctk.CTkLabel(top, text="Dataset: (none selected)", font=ctk.CTkFont(size=12))
        self.dataset_lbl.pack(side="left", padx=12, pady=10)
        ctk.CTkButton(top, text="Browse Dataset (CSV / TSV)", command=self.browse_dataset, width=190).pack(
            side="right", padx=10, pady=10
        )

        controls = ctk.CTkFrame(self.tab_train)
        controls.pack(fill="x", padx=10, pady=(0, 8))

        ctk.CTkLabel(controls, text="Test Split:").pack(side="left", padx=(12, 4), pady=10)
        self.split_entry = ctk.CTkEntry(controls, width=60)
        self.split_entry.insert(0, "0.30")
        self.split_entry.pack(side="left", padx=(0, 16))

        ctk.CTkLabel(controls, text="Laplace Alpha:").pack(side="left", padx=(0, 4))
        self.alpha_entry = ctk.CTkEntry(controls, width=60)
        self.alpha_entry.insert(0, "1.0")
        self.alpha_entry.pack(side="left", padx=(0, 16))

        ctk.CTkButton(controls, text="Train / Retrain Model", command=self.train_model, fg_color="#16A34A", width=180).pack(
            side="right", padx=12, pady=8
        )

        body = ctk.CTkFrame(self.tab_train, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=10, pady=4)

        self.metrics_box = ctk.CTkTextbox(body, width=480, font=ctk.CTkFont(family="Consolas", size=12))
        self.metrics_box.pack(side="left", fill="both", expand=False, padx=(0, 8), pady=4)

        self.cm_holder = ctk.CTkFrame(body, fg_color="#1E293B", corner_radius=8)
        self.cm_holder.pack(side="right", fill="both", expand=True, pady=4)

    def browse_dataset(self):
        path = filedialog.askopenfilename(
            title="Select SMS Spam Collection (spam.csv or SMSSpamCollection)",
            filetypes=[("Datasets", "*.csv *.tsv *.txt *"), ("All files", "*.*")],
        )
        if path:
            self.dataset_path = Path(path)
            self.dataset_lbl.configure(text=f"Dataset: {self.dataset_path.name}")

    def _auto_load_default_dataset(self):
        for candidate in [
            resource_path("data/SMSSpamCollection"),
            resource_path("data/spam.csv"),
            Path("data/SMSSpamCollection"),
            Path("data/spam.csv"),
        ]:
            if candidate.exists():
                self.dataset_path = candidate
                self.dataset_lbl.configure(text=f"Dataset: {candidate.name}")
                self.train_model()
                return

    def train_model(self):
        if not self.dataset_path or not self.dataset_path.exists():
            messagebox.showwarning("No Dataset", "Please browse and select a dataset first.")
            return
        try:
            test_size = float(self.split_entry.get())
            alpha = float(self.alpha_entry.get())
            df = preprocess_dataset(self.dataset_path)
            clf = SpamNaiveBayesClassifier(alpha=alpha)
            metrics = clf.train_and_evaluate(df, test_size=test_size, random_state=42)
        except Exception as exc:
            messagebox.showerror("Training Error", str(exc))
            return

        self.clf = clf
        self.searcher = KeywordBestFirstSearcher(clf)
        self.model_status_lbl.configure(
            text=f"Model Ready  |  Acc: {metrics['accuracy']:.2%}  |  Spam F1: {metrics['f1_spam']:.2%}",
            text_color="#34D399",
        )

        self.metrics_box.delete("1.0", "end")
        self.metrics_box.insert(
            "1.0",
            f"Dataset: {self.dataset_path.name}\n"
            f"Train: {metrics['train_size']} | Test: {metrics['test_size']}\n"
            f"Accuracy:        {metrics['accuracy']:.4f}\n"
            f"F1-Score (Spam): {metrics['f1_spam']:.4f}\n\n"
            f"{metrics['report']}",
        )

        # Render Confusion Matrix inside Tab 2
        if self.cm_canvas is not None:
            self.cm_canvas.get_tk_widget().destroy()
        if self.cm_fig is not None:
            plt.close(self.cm_fig)

        cm = metrics["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(4.6, 3.8), dpi=100)
        fig.patch.set_facecolor("#1E293B")
        ax.set_facecolor("#1E293B")
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Ham", "Pred Spam"], color="white", fontweight="bold")
        ax.set_yticklabels(["Actual Ham", "Actual Spam"], color="white", fontweight="bold")
        ax.set_title("Confusion Matrix", color="white", fontweight="bold", pad=10)
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                ax.text(j, i, f"{val:,}", ha="center", va="center", fontsize=13, fontweight="bold",
                        color="white" if val > cm.max() / 2 else "#0F172A")
        fig.tight_layout()
        self.cm_fig = fig
        self.cm_canvas = FigureCanvasTkAgg(fig, master=self.cm_holder)
        self.cm_canvas.draw()
        self.cm_canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

    # ---------------- TAB 3: READ-ONLY INBOX SCANNER ----------------
    def _build_inbox_tab(self):
        top_bar = ctk.CTkFrame(self.tab_inbox, fg_color="#1E3A5F", corner_radius=6)
        top_bar.pack(fill="x", padx=10, pady=(8, 6))

        ctk.CTkLabel(
            top_bar,
            text="READ-ONLY AGENT: Connects via IMAP (readonly=True, BODY.PEEK[]). Never deletes or modifies emails.",
            text_color="#E0F2FE",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="left", padx=12, pady=8)

        self.guide_btn = ctk.CTkButton(
            top_bar, text="Hide Setup Guide", width=130, fg_color="#0F2942", command=self._toggle_guide
        )
        self.guide_btn.pack(side="right", padx=10, pady=6)

        # First-time setup guide card (shown by default)
        self.guide_card = ctk.CTkFrame(self.tab_inbox, fg_color="#1E293B", corner_radius=8, border_width=1, border_color="#334155")
        self.guide_card.pack(fill="x", padx=10, pady=(0, 6))

        guide_text = (
            "First-Time Setup — How to get your Gmail App Password (30 seconds):\n"
            "  1. Open myaccount.google.com  ->  Security  ->  turn ON 2-Step Verification.\n"
            "  2. Use the top search bar on your Google Account page and search:  App passwords\n"
            "  3. Create an app password named 'SpamLens' and paste the 16-letter code below (spaces are handled automatically)."
        )
        ctk.CTkLabel(
            self.guide_card, text=guide_text, justify="left", anchor="w",
            text_color="#E2E8F0", font=ctk.CTkFont(size=12)
        ).pack(side="left", padx=14, pady=10, fill="x", expand=True)

        ctk.CTkButton(
            self.guide_card,
            text="Open Google Account",
            width=155,
            fg_color="#0F766E",
            command=lambda: webbrowser.open("https://myaccount.google.com/security"),
        ).pack(side="right", padx=12, pady=10)

        form = ctk.CTkFrame(self.tab_inbox)
        form.pack(fill="x", padx=10, pady=4)

        self.imap_host = ctk.CTkEntry(form, width=165, placeholder_text="imap.gmail.com")
        self.imap_host.insert(0, "imap.gmail.com")
        self.imap_host.pack(side="left", padx=(10, 6), pady=10)

        self.imap_email = ctk.CTkEntry(form, width=235, placeholder_text="your.email@gmail.com")
        self.imap_email.pack(side="left", padx=6, pady=10)

        self.imap_pass = ctk.CTkEntry(form, width=205, placeholder_text="16-char App Password", show="*")
        self.imap_pass.pack(side="left", padx=6, pady=10)

        self.imap_limit = ctk.CTkEntry(form, width=55)
        self.imap_limit.insert(0, "15")
        self.imap_limit.pack(side="left", padx=6, pady=10)

        self.scan_btn = ctk.CTkButton(form, text="Scan Inbox (Read-Only)", command=self.start_inbox_scan, fg_color="#2563EB")
        self.scan_btn.pack(side="right", padx=10, pady=10)

        self.scan_summary = ctk.CTkLabel(
            self.tab_inbox,
            text="Enter your Gmail + App Password and click Scan Inbox.",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#CBD5E1",
        )
        self.scan_summary.pack(anchor="w", padx=14, pady=6)

        self.inbox_scroll = ctk.CTkScrollableFrame(self.tab_inbox, fg_color="#0F172A")
        self.inbox_scroll.pack(fill="both", expand=True, padx=10, pady=(4, 10))

    def _toggle_guide(self):
        if self.guide_card.winfo_ismapped():
            self.guide_card.pack_forget()
            self.guide_btn.configure(text="Show Setup Guide")
        else:
            self.guide_card.pack(fill="x", padx=10, pady=(0, 6), before=self.scan_summary.master.winfo_children()[2])
            self.guide_btn.configure(text="Hide Setup Guide")

    def start_inbox_scan(self):
        if not self.searcher:
            messagebox.showwarning("Model Not Ready", "Train the model in Tab 2 first.")
            return
        host = self.imap_host.get().strip()
        addr = self.imap_email.get().strip()
        pwd = self.imap_pass.get().strip()
        if not host or not addr or not pwd:
            messagebox.showwarning("Missing Credentials", "Enter IMAP server, email address, and App Password.")
            return
        try:
            limit = max(1, min(100, int(self.imap_limit.get())))
        except ValueError:
            limit = 20

        self.scan_btn.configure(state="disabled", text="Scanning...")
        self.scan_summary.configure(text="Connecting in read-only mode and analyzing recent emails...")
        for widget in self.inbox_scroll.winfo_children():
            widget.destroy()

        threading.Thread(
            target=self._run_scan_worker, args=(host, addr, pwd, limit), daemon=True
        ).start()

    def _run_scan_worker(self, host: str, addr: str, pwd: str, limit: int):
        try:
            data = scan_inbox_readonly(host, addr, pwd, self.searcher, limit=limit)
            self.after(0, lambda d=data: self._render_scan_results(d))
        except Exception as exc:
            err_msg = str(exc)
            self.after(0, lambda msg=err_msg: self._render_scan_error(msg))

    def _render_scan_error(self, err: str):
        self.scan_btn.configure(state="normal", text="Scan Inbox (Read-Only)")
        self.scan_summary.configure(text=f"Error: {err}", text_color="#F87171")

    def _render_scan_results(self, data: dict):
        self.scan_btn.configure(state="normal", text="Scan Inbox (Read-Only)")
        c = data["counts"]
        self.scan_summary.configure(
            text=f"Scanned: {c['total']}  |  SPAM: {c['spam']}  |  HAM: {c['ham']}  |  Unsupported Language: {c['unsupported']}",
            text_color="#34D399",
        )

        for item in data["emails"]:
            self._add_email_row(item)

    def _add_email_row(self, item: ScannedEmail):
        row = ctk.CTkFrame(self.inbox_scroll, fg_color="#1E293B", corner_radius=8)
        row.pack(fill="x", padx=6, pady=4)

        badge_cfg = {
            "spam": ("SPAM", "#DC2626"),
            "ham": ("HAM", "#0F766E"),
            "unsupported": ("NON-EN", "#B45309"),
        }[item.status]

        ctk.CTkLabel(
            row, text=badge_cfg[0], width=72, corner_radius=6,
            fg_color=badge_cfg[1], text_color="white", font=ctk.CTkFont(size=11, weight="bold")
        ).pack(side="left", padx=8, pady=8)

        info = f"{item.subject[:65]}   |   From: {item.sender[:38]}"
        if item.status == "unsupported":
            info += "   [Language not supported]"
        elif item.top_keywords:
            info += f"   [Keywords: {', '.join(item.top_keywords[:3])}]"

        ctk.CTkLabel(row, text=info, anchor="w", font=ctk.CTkFont(size=12)).pack(
            side="left", fill="x", expand=True, padx=6
        )

        if item.status != "unsupported":
            ctk.CTkButton(
                row,
                text="Inspect Graph",
                width=110,
                fg_color="#334155",
                command=lambda txt=item.body: self._inspect_in_analyzer(txt),
            ).pack(side="right", padx=8, pady=6)

    def _inspect_in_analyzer(self, email_text: str):
        self.tabs.set("1. Live Email Analyzer")
        self.email_box.delete("1.0", "end")
        self.email_box.insert("1.0", email_text)
        self.analyze_email()


if __name__ == "__main__":
    app = SpamLensApp()
    app.mainloop()