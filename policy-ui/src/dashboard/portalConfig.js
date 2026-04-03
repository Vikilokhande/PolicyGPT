import {
  Activity,
  BarChart3,
  Bell,
  BriefcaseBusiness,
  FileCog,
  FileSearch,
  Files,
  LayoutDashboard,
  LifeBuoy,
  MessageSquareText,
  Settings2,
  UserCircle2,
  UsersRound,
} from "lucide-react";

export const portalConfigs = {
  employee: {
    portalName: "Employee Portal",
    routeLabel: "DockTalk Assistant",
    sections: [
      {
        heading: "Assistant",
        items: [
          { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
          { id: "assistant", label: "Assistant", icon: MessageSquareText },
          { id: "queries", label: "My Queries", icon: FileSearch },
        ],
      },
      {
        heading: "Documents",
        items: [
          { id: "upload", label: "Upload Document", icon: Files },
          { id: "requests", label: "My Requests", icon: LifeBuoy },
        ],
      },
      {
        heading: "Account",
        items: [{ id: "profile", label: "Profile", icon: UserCircle2 }],
      },
    ],
    defaultSection: "dashboard",
  },
  admin: {
    portalName: "Admin Portal",
    routeLabel: "DockTalk Assistant",
    sections: [
      {
        heading: "Command",
        items: [
          { id: "dashboard", label: "Overview", icon: LayoutDashboard },
          { id: "assistant", label: "Assistant", icon: MessageSquareText },
          { id: "library", label: "Policy Library", icon: Files },
          { id: "upload", label: "Upload Policy", icon: FileCog },
        ],
      },
      {
        heading: "Operations",
        items: [
          { id: "analytics", label: "Analytics", icon: BarChart3 },
          { id: "settings", label: "Settings", icon: Settings2 },
        ],
      },
    ],
    defaultSection: "dashboard",
  },
  hr: {
    portalName: "HR Portal",
    routeLabel: "DockTalk Assistant",
    sections: [
      {
        heading: "Workspace",
        items: [
          { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
          { id: "assistant", label: "Assistant", icon: MessageSquareText },
          { id: "services", label: "Employee Services", icon: UsersRound },
          { id: "requests", label: "Requests Dashboard", icon: Bell },
        ],
      },
      {
        heading: "Analytics",
        items: [
          { id: "analytics", label: "Query Analytics", icon: BarChart3 },
          { id: "impact", label: "Policy Impact", icon: Activity },
          { id: "reports", label: "Reports", icon: BriefcaseBusiness },
        ],
      },
    ],
    defaultSection: "dashboard",
  },
};
