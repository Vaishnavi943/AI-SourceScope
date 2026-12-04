import { NavLink } from "react-router-dom";
import { Moon, Sun, FileSearch } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useSettings } from "@/store/useSettings";
import { cn } from "@/lib/utils";

const LINKS = [
  { to: "/ask", label: "Ask" },
  { to: "/search", label: "Search" },
  { to: "/library", label: "Library" },
  { to: "/eval", label: "Eval" },
  { to: "/about", label: "About" },
];

export function Navbar() {
  const { theme, toggleTheme } = useSettings();
  return (
    <header className="sticky top-0 z-10 border-b bg-background/80 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-6xl items-center gap-4 px-4">
        <NavLink to="/" className="flex items-center gap-2 font-semibold">
          <FileSearch className="h-5 w-5 text-primary" aria-hidden /> SourceScope
        </NavLink>
        <nav className="flex flex-1 items-center gap-1 overflow-x-auto">
          {LINKS.map((l) => (
            <NavLink key={l.to} to={l.to}
              className={({ isActive }) =>
                cn("rounded-lg px-3 py-1.5 text-sm transition-colors hover:bg-muted",
                   isActive ? "bg-muted font-medium" : "text-muted-foreground")}>
              {l.label}
            </NavLink>
          ))}
        </nav>
        <Button variant="ghost" size="icon" onClick={toggleTheme} aria-label="Toggle dark mode">
          {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </Button>
      </div>
    </header>
  );
}
