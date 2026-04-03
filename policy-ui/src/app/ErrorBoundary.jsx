import React from "react";

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError() {
    return { hasError: true };
  }

  componentDidCatch(error, errorInfo) {
    console.error("Application error boundary caught an error.", error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="authPage">
          <div className="authCard">
            <h1>Something went wrong</h1>
            <p className="authSubtitle">
              The application hit an unexpected error. Refresh the page to try again.
            </p>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
