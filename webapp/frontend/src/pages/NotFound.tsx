import { Compass } from "lucide-react";
import { Link } from "react-router";
import { EmptyState } from "@/components/domain";
import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <div className="mx-auto max-w-2xl p-8">
      <EmptyState
        icon={<Compass />}
        title="Page not found"
        action={
          <Button asChild>
            <Link to="/">Back to home</Link>
          </Button>
        }
      >
        The address does not match any page. Analyses live at /a/&lt;id&gt;.
      </EmptyState>
    </div>
  );
}
