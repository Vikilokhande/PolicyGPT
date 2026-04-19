import { useState } from "react";
import {
  ArrowRight,
  BarChart3,
  BriefcaseBusiness,
  Files,
  LayoutDashboard,
  LogIn,
  MessageSquareText,
  Search,
  ShieldCheck,
  Sparkles,
  UserPlus,
} from "lucide-react";
import { Link, Navigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { getDashboardPath } from "../utils/roles";
import systemOverviewVisual from "../assets/home-system-overview.svg";
import workspaceOverviewVisual from "../assets/home-workspace-visual.svg";

const quickTags = ["Policies", "Workflows", "HR requests", "Analytics"];

const previewItems = [
  {
    title: "Search-ready entry point",
    description: "Start from a clean help-center style homepage before moving into the existing workspace.",
    icon: Search,
  },
  {
    title: "Role-based routing",
    description: "Employees, HR teams, and administrators continue into their current dashboards after sign-in.",
    icon: ShieldCheck,
  },
  {
    title: "Workspace continuity",
    description: "Chat, uploads, requests, and reporting stay in the same production flows already in place.",
    icon: LayoutDashboard,
  },
];

const featureCards = [
  {
    title: "Assistant Chat",
    description: "Ask DockTalk Assistant about policies, procedures, and uploaded documents in a familiar chat workspace.",
    icon: MessageSquareText,
    accentClassName: "homeFeatureIconBlue",
  },
  {
    title: "Document Management",
    description: "Organize policy uploads, search document collections, and keep operational knowledge easy to access.",
    icon: Files,
    accentClassName: "homeFeatureIconTeal",
  },
  {
    title: "HR Requests",
    description: "Guide employee service questions into the existing HR request flow without changing current operations.",
    icon: BriefcaseBusiness,
    accentClassName: "homeFeatureIconPurple",
  },
  {
    title: "Analytics",
    description: "Track adoption, document usage, and query activity with the analytics views already available in the platform.",
    icon: BarChart3,
    accentClassName: "homeFeatureIconSlate",
  },
];

const heroMetrics = [
  { value: "3", label: "Role-aware portals" },
  { value: "100%", label: "Current workflows preserved" },
  { value: "2", label: "Direct entry paths" },
];

const overviewCards = [
  {
    title: "Workspace preview",
    description:
      "Show the assistant experience up front, then continue into the same employee, HR, and admin chat routes after sign-in.",
    image: workspaceOverviewVisual,
    imageAlt: "Illustration of the DockTalk assistant workspace",
    tag: "Chat workspace",
    linkTo: "/login",
    linkLabel: "Login to continue",
  },
  {
    title: "System overview",
    description:
      "Explain how login, registration, role routing, chat, documents, requests, and analytics fit together without changing endpoints.",
    image: systemOverviewVisual,
    imageAlt: "Illustration of the DockTalk system overview and role-based routing",
    tag: "Routing overview",
    linkTo: "/register",
    linkLabel: "Register a user",
  },
];

export default function HomePage() {
  const { user, loading } = useAuth();
  const [searchValue, setSearchValue] = useState("");

  if (loading) {
    return <div className="loading">Loading application...</div>;
  }

  if (user) {
    return <Navigate to={getDashboardPath(user.role)} replace />;
  }

  return (
    <div className="homePage">
      <div className="homeShell">
        <header className="homeNavbar glassPanel">
          <Link className="homeBrand" to="/">
            <span className="homeBrandMark">DT</span>
            <span className="homeBrandCopy">
              <strong>DockTalk</strong>
              <small>Enterprise Document Intelligence Platform</small>
            </span>
          </Link>

          <div className="homeNavActions">
            <Link className="ghostButton homeNavButton" to="/login">
              <LogIn size={18} strokeWidth={2.1} />
              Login
            </Link>
            <Link className="authButton homeNavButton" to="/register">
              <UserPlus size={18} strokeWidth={2.1} />
              Register
            </Link>
          </div>
        </header>

        <main className="homeContent">
          <section className="homeHero glassPanel">
            <div className="homeHeroCopy">
              <span className="authBrandBadge homeHeroBadge">
                <Sparkles size={14} strokeWidth={2.2} />
                DockTalk Help Center
              </span>

              <div className="homeHeroHeading">
                <h1>Enterprise Document Intelligence Platform</h1>
                <p className="homeHeroSubtitle">
                  Search company policies, documents and workflows instantly.
                </p>
              </div>

              <p className="homeHeroDescription">
                DockTalk gives employees, HR teams, and administrators a modern
                starting point for finding answers, reviewing documents, and
                moving into the correct workspace without changing the system
                behind it.
              </p>

              <form
                className="homeSearchShell"
                role="search"
                onSubmit={(event) => event.preventDefault()}
              >
                <div className="homeSearchBar">
                  <div className="homeSearchInputWrap">
                    <Search size={20} strokeWidth={2.1} className="homeSearchIcon" />
                    <input
                      className="homeSearchInput"
                      value={searchValue}
                      onChange={(event) => setSearchValue(event.target.value)}
                      placeholder="Search policies, handbooks, HR workflows, or uploaded documents"
                      aria-label="Search DockTalk"
                    />
                  </div>

                  <button className="primaryButton homeSearchButton" type="button">
                    Search
                  </button>
                </div>

                <div className="homeQuickTags" aria-hidden="true">
                  {quickTags.map((tag) => (
                    <span className="homeQuickTag" key={tag}>
                      {tag}
                    </span>
                  ))}
                </div>
              </form>

              <div className="buttonRow homeHeroActions">
                <Link className="authButton homeCtaButton" to="/login">
                  Open workspace
                  <ArrowRight size={18} strokeWidth={2.1} />
                </Link>
                <Link className="ghostButton homeCtaButton" to="/register">
                  Create account
                </Link>
              </div>
            </div>

            <aside className="homeHeroAside">
              <div className="homePreviewCard">
                <div className="homePreviewVisualShell">
                  <img
                    src={workspaceOverviewVisual}
                    alt="Preview of the DockTalk workspace layout"
                    className="homePreviewVisual"
                  />
                </div>

                <div className="homePreviewHeader">
                  <span className="homePreviewHeaderIcon">
                    <ShieldCheck size={24} strokeWidth={2.1} />
                  </span>
                  <div>
                    <strong>Built for the existing DockTalk workflow</strong>
                    <span>
                      Add a polished first impression while keeping current chat,
                      upload, HR, and analytics flows exactly where users expect
                      them.
                    </span>
                  </div>
                </div>

                <div className="homeMetricStrip" aria-label="System summary">
                  {heroMetrics.map(({ value, label }) => (
                    <div className="homeMetricCard" key={label}>
                      <strong>{value}</strong>
                      <span>{label}</span>
                    </div>
                  ))}
                </div>

                <div className="homePreviewList">
                  {previewItems.map(({ title, description, icon: Icon }) => (
                    <div className="homePreviewItem" key={title}>
                      <span className="homePreviewItemIcon">
                        <Icon size={20} strokeWidth={2.1} />
                      </span>
                      <div>
                        <strong>{title}</strong>
                        <span>{description}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </aside>
          </section>

          <section className="homeOverviewSection glassPanel">
            <div className="sectionHeading homeSectionHeading">
              <div>
                <span className="eyebrow">System Overview</span>
                <h2>A clearer front door for the same DockTalk platform</h2>
              </div>
              <p>
                The landing page introduces the product visually, keeps login and
                registration one click away, and leaves the existing protected
                routes untouched.
              </p>
            </div>

            <div className="homeOverviewGrid">
              {overviewCards.map(({ title, description, image, imageAlt, tag, linkTo, linkLabel }) => (
                <article className="homeOverviewCard" key={title}>
                  <div className="homeOverviewImageWrap">
                    <span className="homeOverviewBadge">{tag}</span>
                    <img src={image} alt={imageAlt} className="homeOverviewImage" />
                  </div>
                  <div className="homeOverviewBody">
                    <h3>{title}</h3>
                    <p>{description}</p>
                    <Link className="ghostButton homeOverviewLink" to={linkTo}>
                      {linkLabel}
                      <ArrowRight size={16} strokeWidth={2.1} />
                    </Link>
                  </div>
                </article>
              ))}
            </div>
          </section>

          <section className="homeFeatureSection">
            <div className="sectionHeading homeSectionHeading">
              <div>
                <span className="eyebrow">Platform Highlights</span>
                <h2>Everything teams already use, presented more clearly</h2>
              </div>
              <p>
                The homepage introduces the product like a help center while
                pointing users into the same production features already powering
                DockTalk.
              </p>
            </div>

            <div className="homeFeatureGrid">
              {featureCards.map(({ title, description, icon: Icon, accentClassName }) => (
                <article className="homeFeatureCard glassPanel" key={title}>
                  <div className="homeFeatureCardTitle">
                    <span className={`homeFeatureIcon ${accentClassName}`}>
                      <Icon size={24} strokeWidth={2.1} />
                    </span>
                    <ArrowRight size={18} strokeWidth={2.1} className="homeFeatureArrow" />
                  </div>
                  <h3>{title}</h3>
                  <p>{description}</p>
                </article>
              ))}
            </div>
          </section>
        </main>
      </div>
    </div>
  );
}
