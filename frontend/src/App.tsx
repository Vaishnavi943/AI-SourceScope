import { useEffect } from "react";
import { Route, Routes } from "react-router-dom";
import { Navbar } from "@/components/Navbar";
import { useSettings } from "@/store/useSettings";
import Home from "@/pages/Home";
import Ask from "@/pages/Ask";
import Search from "@/pages/Search";
import Library from "@/pages/Library";
import Eval from "@/pages/Eval";
import About from "@/pages/About";

export default function App() {
  const theme = useSettings((s) => s.theme);
  // Tailwind's dark mode looks for a "dark" class on <html>.
  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  return (
    <div className="min-h-screen">
      <Navbar />
      <main>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/ask" element={<Ask />} />
          <Route path="/search" element={<Search />} />
          <Route path="/library" element={<Library />} />
          <Route path="/eval" element={<Eval />} />
          <Route path="/about" element={<About />} />
        </Routes>
      </main>
    </div>
  );
}
